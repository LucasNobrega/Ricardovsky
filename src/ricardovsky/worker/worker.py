"""The job loop (TLD-0007): claims the oldest queued job, runs its step, writes progress and the result; one worker
per data dir, a heartbeat for the page, recovery after a crash. The app (in Docker, no torch) and this process (host
.venv) share data/ricardovsky.db through the bind mount: the app queues and cancels, the worker claims, reports and
finishes. It never migrates the DB: the app does that at startup, so the worker only checks the schema is new enough."""
import fcntl
import os
import signal
import sqlite3
import sys
import threading
import time
import traceback

from ricardovsky.worker.steps import Cancelled

SCHEMA_VERSION = 10  # the player's person (TLD-0035): the Strokes step reads it
SERVICE = "ricardovsky-worker"  # the systemd user unit make deploy installs (TLD-0013)


class Worker:
    progress_every_s = 1.0
    heartbeat_every_s = 2.0

    def __init__(self, app, steps):
        self.app, self.data, self.steps = app, app.data, steps  # steps: {name: Step}

    def session(self):
        """One short transaction per call, so the app's writes never wait long on the worker."""
        return self.app.db.session()

    def recover(self):
        """Jobs a dead worker left behind (lock() makes sure no other worker is running them)."""
        with self.session() as s:
            s.jobs.recover()
        self.data.remove_parts()

    def claim(self):
        """The oldest queued job, now running; None when the queue is empty."""
        with self.session() as s:
            return s.jobs.claim()

    def reporter(self, job_id):
        """progress(fraction) for a step: written about once a second, and always at 1 (just before the result lands).
        A write that touches no row means the job is no longer running (cancelled): raise to stop the step."""
        last = float("-inf")  # monotonic() can be under progress_every_s on a fresh boot

        def progress(fraction):
            nonlocal last
            if fraction < 1 and time.monotonic() - last < self.progress_every_s:
                return
            last = time.monotonic()
            with self.session() as s:
                running = s.jobs.progress(job_id, fraction)
            if not running:
                raise Cancelled
        return progress

    def finish(self, job_id, status, message):
        with self.session() as s:
            s.jobs.finish(job_id, status, message)

    def run_job(self, job):
        print(f"job {job['id']}: {job['step']} {job['filename']}", flush=True)
        t0 = time.monotonic()
        try:
            if os.path.basename(job["filename"]) != job["filename"]:  # the name comes from the DB; never leave data/ or poses/
                raise ValueError(f"not a plain file name: {job['filename']}")
            message = self.steps[job["step"]].run(job["filename"], self.reporter(job["id"]))
        except Cancelled:
            with self.session() as s:
                s.jobs.cancelled(job["id"])
            print(f"job {job['id']}: cancelled after {time.monotonic() - t0:.1f} s", flush=True)
        except KeyboardInterrupt:
            self.finish(job["id"], "failed", "worker stopped")
            raise
        except Exception as e:  # noqa: BLE001 - any failure of a step is the job's result, shown in the UI
            traceback.print_exc()
            self.finish(job["id"], "failed", traceback.format_exception_only(e)[-1].strip())
        else:
            self.finish(job["id"], "done", message)
            print(f"job {job['id']}: done in {time.monotonic() - t0:.1f} s, {message}", flush=True)
        finally:
            self.free_gpu()

    @staticmethod
    def free_gpu():
        """Give the step's GPU memory back: torch keeps it cached, and an idle worker held 4.8 of the 6 GB."""
        if torch := sys.modules.get("torch"):
            import gc
            gc.collect()
            torch.cuda.empty_cache()

    def heartbeat(self, stop):
        while not stop.is_set():  # a thread, so it keeps beating while a step holds the main thread for minutes
            self.data.heartbeat.touch()
            stop.wait(self.heartbeat_every_s)

    def lock(self):
        """One worker per data dir: recover() would fail another worker's running job. The kernel drops the lock on a crash."""
        f = open(self.data.heartbeat, "a")  # noqa: SIM115 - held open while the worker runs
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            sys.exit(f"another worker is already running on {self.data.root}"
                     f" (the service? systemctl --user stop {SERVICE})")
        return f

    def check_schema(self):
        version = self.app.db.version()
        if version < SCHEMA_VERSION:
            sys.exit(f"{self.app.db.path} is at schema version {version}, the worker needs {SCHEMA_VERSION}: "
                     "start the app once (make deploy) so it migrates the DB")

    def run(self):
        """Until Ctrl-C (or SIGTERM): a running job is marked failed; a crash is caught at the next start."""
        self.check_schema()
        held = self.lock()
        signal.signal(signal.SIGTERM, signal.default_int_handler)  # docker/systemd stop = Ctrl-C
        stop = threading.Event()
        beat = threading.Thread(target=self.heartbeat, args=(stop,), daemon=True)
        beat.start()
        self.recover()
        print(f"worker: waiting for jobs in {self.app.db.path} (Ctrl-C stops)", flush=True)
        try:
            self.loop()
        except KeyboardInterrupt:
            print("worker: stopped")
        finally:
            stop.set()
            beat.join()
            os.utime(self.data.heartbeat, (0, 0))  # offline at once; the file stays, so the lock is never on a deleted file
            held.close()

    def loop(self):
        while True:
            try:
                job = self.claim()
                if job:
                    self.run_job(job)
                else:
                    time.sleep(1)
            except sqlite3.OperationalError as e:  # e.g. "database is locked" past the busy timeout: retry
                print(f"worker: {e}; retrying", flush=True)
                time.sleep(1)
