"""Pipeline worker (TLD-0007): runs the jobs the web app queues, one at a time, on the host GPU.

usage: make worker   (python -m worker [--model yolo26m-pose.pt]; RICARDOVSKY_DATA like the app, default data/)
       Pose settings: [pose] in ricardovsky.toml (TLD-0008), read once at start; a bad value stops the worker.
       make pose     (python -m worker pose VIDEO [-o OUT] [--render MP4] [--model ...]: one run, no DB, no queue)

The app (in Docker, no torch) and this process (host .venv) share data/ricardovsky.db through the bind mount.
The app queues and cancels; the worker claims, reports progress, and finishes. It never migrates the DB:
the app does that at startup, so the worker only checks the schema is new enough.
Ctrl-C (or SIGTERM) marks the running job failed and exits; a crash is caught at the next start.
"""
import argparse
import fcntl
import json
import os
import signal
import sqlite3
import sys
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

from engines.pose.params import PoseParams
from shared import config, db, files

NOW = "strftime('%Y-%m-%dT%H:%M:%SZ', 'now')"
SCHEMA_VERSION = 2  # the jobs table
PROGRESS_EVERY_S = 1.0
HEARTBEAT_EVERY_S = 2.0
PARAMS = PoseParams()  # main() and pose_once() set it from ricardovsky.toml (+ flags)


class Cancelled(Exception):
    pass


def sql(query, *args):
    """One short transaction per call, so the app's writes never wait long on the worker."""
    con = db.connect()
    try:
        with con:
            return con.execute(query, args).fetchall()
    finally:
        con.close()


def recover():
    """Jobs a dead worker left behind (lock() makes sure no other worker is running them)."""
    sql(f"UPDATE jobs SET status = 'failed', message = 'worker restarted', finished_at = {NOW} WHERE status = 'running'")
    sql(f"UPDATE jobs SET status = 'cancelled', finished_at = {NOW} WHERE status = 'cancelling'")
    for p in files.POSES.glob("*.json.part"):  # a killed worker's half-written file
        p.unlink(missing_ok=True)


def claim():
    """The oldest queued job, now running; None when the queue is empty. One statement, so atomic."""
    rows = sql(f"""UPDATE jobs SET status = 'running', progress = 0, started_at = {NOW}
        WHERE id = (SELECT id FROM jobs WHERE status = 'queued' ORDER BY id LIMIT 1)
        RETURNING id, step, (SELECT filename FROM videos WHERE videos.id = jobs.video_id) AS filename""")
    return rows[0] if rows else None


def reporter(job_id):
    """progress(fraction) for a step: written about once a second, and always at 1 (just before the result lands).
    A write that touches no row means the job is no longer running (cancelled): raise to stop the step."""
    last = float("-inf")  # monotonic() can be under PROGRESS_EVERY_S on a fresh boot

    def progress(fraction):
        nonlocal last
        if fraction < 1 and time.monotonic() - last < PROGRESS_EVERY_S:
            return
        last = time.monotonic()
        if not sql("UPDATE jobs SET progress = ? WHERE id = ? AND status = 'running' RETURNING id", fraction, job_id):
            raise Cancelled
    return progress


def pose(filename, progress):
    if os.path.basename(filename) != filename:  # the name comes from the DB; never write outside poses/
        raise ValueError(f"not a plain file name: {filename}")
    video = files.video_path(filename)
    if not video.is_file():
        raise FileNotFoundError(f"{filename} is no longer in data/")
    # torch + ultralytics: only a real run needs them, so tests/test_worker.py runs without
    from engines.pose import pipeline

    doc, raw, _, _ = pipeline.run(str(video), PARAMS, progress=progress)  # same settings as make pose: same file
    out = files.pose_path(filename)
    out.parent.mkdir(exist_ok=True)
    files.write_atomic(out, json.dumps(doc), lambda: progress(1.0))  # last chance to cancel: the previous file stays
    seen = int((~np.isnan(raw[:, 0, 0])).sum())  # frames with the stitched player, as make pose prints
    return f"{seen}/{len(raw)} frames, {len(doc['id_switches'])} id switches"


STEPS = {"pose": pose}  # step name (jobs.step CHECK) -> fn(filename, progress) -> summary message


def finish(job_id, status, message):
    # cancelling too: a cancel that lands after the last progress write is too late, the result is in place
    sql(f"UPDATE jobs SET status = ?, message = ?, progress = iif(? = 'done', 1, progress), finished_at = {NOW}"
        " WHERE id = ? AND status IN ('running', 'cancelling')", status, message, status, job_id)


def run_job(job):
    print(f"job {job['id']}: {job['step']} {job['filename']}", flush=True)
    t0 = time.monotonic()
    try:
        message = STEPS[job["step"]](job["filename"], reporter(job["id"]))
    except Cancelled:
        sql(f"UPDATE jobs SET status = 'cancelled', finished_at = {NOW} WHERE id = ? AND status = 'cancelling'", job["id"])
        print(f"job {job['id']}: cancelled after {time.monotonic() - t0:.1f} s", flush=True)
    except KeyboardInterrupt:
        finish(job["id"], "failed", "worker stopped")
        raise
    except Exception as e:  # noqa: BLE001 - any failure of a step is the job's result, shown in the UI
        traceback.print_exc()
        finish(job["id"], "failed", traceback.format_exception_only(e)[-1].strip())
    else:
        finish(job["id"], "done", message)
        print(f"job {job['id']}: done in {time.monotonic() - t0:.1f} s, {message}", flush=True)


def heartbeat(stop):
    while not stop.is_set():  # a thread, so it keeps beating while a step holds the main thread for minutes
        files.HEARTBEAT.touch()
        stop.wait(HEARTBEAT_EVERY_S)


def lock():
    """One worker per data dir: recover() would fail another worker's running job. The kernel drops the lock on a crash."""
    f = open(files.HEARTBEAT, "a")  # noqa: SIM115 - held open while the worker runs
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        sys.exit(f"another worker is already running on {files.DATA}")
    return f


def pose_once(args):
    """python -m worker pose VIDEO: the same engine run as a pose job, on any file, writing -o; no DB (make pose)."""
    p = argparse.ArgumentParser(prog="python -m worker pose", description="Track the near player's body: contract v1 JSON.")
    p.add_argument("video")
    p.add_argument("-o", "--out", default="out.json", help="keypoints JSON path")
    p.add_argument("--render", metavar="MP4", help="also write a video with the skeleton burned in")
    p.add_argument("--model", help="pose weights (default: [pose] model)")
    p.add_argument("--conf", type=float, help="min keypoint confidence to trust (default: [pose] conf)")
    p.add_argument("--max-gap", type=float, dest="max_gap_s", help="longest gap to fill, seconds")
    p.add_argument("--window", type=float, dest="window_s", help="smoothing window, seconds")
    a = p.parse_args(args)
    flags = {k: getattr(a, k) for k in ("model", "conf", "max_gap_s", "window_s") if getattr(a, k) is not None}
    params = replace(settings(), **flags)  # a flag beats the file; PoseParams checks it again
    from engines.pose import pipeline, render

    doc, raw, sm, meta_frames = pipeline.run(a.video, params)
    files.write_atomic(Path(a.out), json.dumps(doc))
    if a.render:
        render.render(a.video, a.render, raw, sm, params.conf)

    fps, switches = doc["fps"], doc["id_switches"]
    print(f"{len(raw)} frames decoded ({meta_frames} in metadata), {fps:.3f} fps, "
          f"{(~np.isnan(raw[:, 0, 0])).sum()} with the player -> {a.out}")
    if len(raw) != meta_frames:
        print("WARNING: decoded frame count != metadata; the overlay may drift")
    print(f"id switches: {len(switches)}", switches)
    found = (~np.isnan(sm[:, :, 0])).mean(axis=0)
    print("coverage per joint:", ", ".join(f"{n} {c:.0%}" for n, c in zip(doc["keypoints"], found)))


def settings():
    try:
        return config.pose_params(config.load(), PoseParams)
    except ValueError as e:
        sys.exit(f"worker: {e}")


def main():
    global PARAMS
    if sys.argv[1:2] == ["pose"]:
        return pose_once(sys.argv[2:])
    p = argparse.ArgumentParser(prog="python -m worker", description=__doc__.split("\n")[0],
                                epilog="python -m worker pose -h: one run on a file, no DB")
    p.add_argument("--model", help="pose weights (default: [pose] model)")
    model = p.parse_args().model
    PARAMS = settings()
    if model:
        PARAMS = replace(PARAMS, model=model)

    version = sql("PRAGMA user_version")[0][0]
    if version < SCHEMA_VERSION:
        sys.exit(f"{db.DB} is at schema version {version}, the worker needs {SCHEMA_VERSION}: "
                 "start the app once (make deploy) so it migrates the DB")
    held = lock()
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # docker/systemd stop = Ctrl-C
    stop = threading.Event()
    beat = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    beat.start()
    recover()
    print(f"worker: waiting for jobs in {db.DB} (Ctrl-C stops)", flush=True)
    try:
        while True:
            try:
                job = claim()
                if job:
                    run_job(job)
                else:
                    time.sleep(1)
            except sqlite3.OperationalError as e:  # e.g. "database is locked" past the busy timeout: retry
                print(f"worker: {e}; retrying", flush=True)
                time.sleep(1)
    except KeyboardInterrupt:
        print("worker: stopped")
    finally:
        stop.set()
        beat.join()
        os.utime(files.HEARTBEAT, (0, 0))  # offline at once; the file stays, so the lock is never on a deleted file
        held.close()


if __name__ == "__main__":
    main()
