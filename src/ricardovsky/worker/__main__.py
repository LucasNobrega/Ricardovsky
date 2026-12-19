"""Pipeline worker (TLD-0007): runs the jobs the web app queues, one at a time, on the host GPU.

usage: make worker   (python -m ricardovsky.worker [--model yolo26m-pose.pt]; RICARDOVSKY_DATA like the app, default data/)
       Pose settings: [pose] in ricardovsky.toml (TLD-0008), read once at start; a bad value stops the worker.
       make pose     (python -m ricardovsky.worker pose VIDEO [-o OUT] [--render MP4] [--model ...]: one run, no DB, no queue)
       make eval-strokes (python -m ricardovsky.worker eval-strokes [-o REPORT.md]: stroke spotting vs the labels, DB read-only)
       make train-racket (python -m ricardovsky.worker train-racket: racket keypoints fine-tuned on RacketVision, TLD-0011)
       make deploy   (python -m ricardovsky.worker service: installs and restarts the worker as a systemd user service, TLD-0013)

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
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

from ricardovsky import config
from ricardovsky.engines.pose.params import PoseParams
from ricardovsky.storage import db, files

NOW = "strftime('%Y-%m-%dT%H:%M:%SZ', 'now')"
SCHEMA_VERSION = 6  # the objects step (TLD-0011)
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
    for p in [*files.POSES.glob("*.json.part"), *files.OBJECTS.glob("*.json.part")]:  # a killed worker's half-written file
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
    video = files.video_path(filename)
    if not video.is_file():
        raise FileNotFoundError(f"{filename} is no longer in data/")
    # torch + ultralytics: only a real run needs them, so tests/test_worker.py runs without
    from ricardovsky.engines.pose import pipeline

    doc, raw, _, _ = pipeline.run(str(video), PARAMS, progress=progress)  # same settings as make pose: same file
    out = files.pose_path(filename)
    out.parent.mkdir(exist_ok=True)
    files.write_atomic(out, json.dumps(doc), lambda: progress(1.0))  # last chance to cancel: the previous file stays
    seen = int((~np.isnan(raw[:, 0, 0])).sum())  # frames with the stitched player, as make pose prints
    return f"{seen}/{len(raw)} frames, {len(doc['id_switches'])} id switches"


def strokes(filename, progress):
    """Stage 1 stroke spotting (TLD-0010) on the pose file, saved as a new auto stroke set (TLD-0012); none is overwritten."""
    from dataclasses import asdict

    from ricardovsky.engines.strokes.detect import StrokeParams, detect

    path = files.pose_path(filename)
    if not path.is_file():
        raise FileNotFoundError("no pose file yet: run Body pose first")
    [(vid, hand)] = sql("SELECT v.id, p.hand FROM videos v LEFT JOIN players p ON p.id = v.player_id WHERE v.filename = ?", filename)
    params = StrokeParams()
    pred = detect(json.loads(path.read_text()), hand or "right", params)
    progress(1.0)  # last chance to cancel: nothing is written yet
    name = f"Auto {time.strftime('%Y-%m-%d %H:%M:%S')}"  # ponytail: two runs in one second clash (UNIQUE, the job fails)
    con = db.connect()
    try:
        with con:  # the set and its strokes land together
            set_id = con.execute("INSERT INTO stroke_sets (video_id, name, source, params) VALUES (?, ?, 'auto', ?) RETURNING id",
                                 (vid, name, json.dumps(asdict(params)))).fetchone()[0]
            con.executemany("INSERT INTO strokes (set_id, type, start_s, contact_s, end_s, score) VALUES (?, ?, ?, ?, ?, ?)",
                            [(set_id, s["type"], s["start_s"], s["contact_s"], s["end_s"], s["score"]) for s in pred])
    finally:
        con.close()
    return f"{len(pred)} stroke{'s' * (len(pred) != 1)} in {name}"


def court(filename, progress):
    """The court in each camera shot (TLD-0014). A re-run replaces the shots the owner never edited and keeps the rest."""
    from ricardovsky.domain import court as model
    from ricardovsky.engines.court.detect import run

    video = files.video_path(filename)
    if not video.is_file():
        raise FileNotFoundError(f"{filename} is no longer in data/")
    doc = run(video, model.METRES, model.LINES, progress=progress)
    progress(1.0)  # last chance to cancel: nothing is written yet
    con = db.connect()
    try:
        with con:  # the old shots go and the new ones land together
            [(vid,)] = con.execute("SELECT id FROM videos WHERE filename = ?", (filename,)).fetchall()
            con.execute("DELETE FROM court_shots WHERE video_id = ? AND NOT edited", (vid,))
            kept = con.execute("SELECT start_frame, end_frame FROM court_shots WHERE video_id = ?", (vid,)).fetchall()
            # same video, same settings: the same shots, so an edited shot stands where its new twin would.
            # ponytail: after an engine change a new shot overlapping an edited one is dropped, leaving frames with no
            # shot (no court, no Place court); split the new shot around the edited one if that ever matters
            new = [s for s in doc["shots"] if not any(s["start"] < e and b < s["end"] for b, e in kept)]
            con.executemany("INSERT INTO court_shots (video_id, start_frame, end_frame, auto, keypoints, score)"
                            " VALUES (?, ?, ?, ?, ?, ?)",
                            [(vid, s["start"], s["end"], s["keypoints"] and json.dumps(s["keypoints"]),
                              s["keypoints"] and json.dumps(s["keypoints"]), s["score"]) for s in new])
    finally:
        con.close()
    found = sum(s["keypoints"] is not None for s in doc["shots"])
    return f"court in {found}/{len(doc['shots'])} shots" + (f", {len(kept)} edited kept" if kept else "")


def objects(filename, progress):
    """The ball and the near racket (TLD-0011): the ball detected on every frame, cleaned into flights, bounces placed
    on the court; the racket nearest the racket hand, when make train-racket has made its weights."""
    import subprocess
    from dataclasses import asdict

    from ricardovsky.domain import court as model
    from ricardovsky.engines.objects import ball, racket
    from ricardovsky.engines.objects.track import TrackParams, clean, pick, to_court

    video = files.video_path(filename)
    if not video.is_file():
        raise FileNotFoundError(f"{filename} is no longer in data/")
    if not files.pose_path(filename).is_file():
        raise FileNotFoundError("no pose file yet: run Body pose first")
    weights = ball.fetch(files.DATA / "models" / "racketvision_balltrack.weights.pt")
    shots = [(s, e, kp and json.loads(kp)) for s, e, kp in sql(
        "SELECT start_frame, end_frame, keypoints FROM court_shots s JOIN videos v ON v.id = s.video_id"
        " WHERE v.filename = ? ORDER BY start_frame", filename)]
    racket_weights = files.DATA / "models" / RACKET_WEIGHTS
    share = 0.6 if racket_weights.is_file() else 1.0  # of the progress bar: the ball pass, then the racket pass
    dets, frames, fps, (width, height) = ball.detect(video, weights, cuts=[s for s, _, _ in shots],
                                                     progress=lambda x: progress(x * share))
    params = TrackParams()
    dets = pick(dets, fps, width, params)  # {frame: (x, y, conf)}
    pose = json.loads(files.pose_path(filename).read_text())["smooth"]
    court_of = {f: kp for s, e, kp in shots if kp for f in range(s, e)}
    track, filled, events, dropped = clean(
        {f: d[:2] for f, d in dets.items()}, frames, fps, width, cuts=[s for s, _, _ in shots], params=params, pose=pose,
        ground=lambda f, xy: to_court(xy, court_of[f], model.METRES) if f in court_of else None,
        court=(model.DOUBLES, model.HALF_LENGTH))
    fill = set(filled)  # a filled frame may hold a dropped detection: its conf is not the ball's
    rackets = None  # no racket model yet: the page says so
    if racket_weights.is_file():
        [(hand,)] = sql("SELECT p.hand FROM videos v LEFT JOIN players p ON p.id = v.player_id WHERE v.filename = ?",
                        filename)
        every = racket.detect(video, racket_weights, total=frames, progress=lambda x: progress(share + x * (1 - share)))
        rackets = [None if (r := racket.near(rs, pose[f] if f < len(pose) else None, hand)) is None
                   else {"box": r[0], "kp": r[1]}
                   for f, rs in enumerate(every[:frames] + [[]] * (frames - len(every)))]  # one entry per frame, like ball
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], check=False, capture_output=True, text=True,
                            cwd=Path(__file__).parent).stdout.strip() or None
    doc = {"version": 1, "video": filename, "fps": fps, "frames": frames, "width": width, "height": height,
           "ball": [None if p is None else [round(p[0], 1), round(p[1], 1), None if f in fill else dets[f][2]]
                    for f, p in enumerate(track)],
           "ball_fill": filled, "events": [{"frame": f, "kind": k, "court": m} for f, k, m in events],
           "racket": rackets,
           "params": {"ball_model": ball.URL, "ball_sha256": ball.SHA256, **asdict(params),
                      "racket_model": racket_weights.name if rackets is not None else None, "commit": commit}}
    out = files.objects_path(filename)
    out.parent.mkdir(exist_ok=True)
    files.write_atomic(out, json.dumps(doc), lambda: progress(1.0))  # last chance to cancel: the previous file stays
    seen = sum(p is not None for p in track) - len(filled)
    near = "no racket model: make train-racket" if rackets is None else \
        f"racket in {sum(r is not None for r in rackets)}/{frames}"
    return (f"ball in {seen + len(filled)}/{frames} frames ({len(filled)} filled, {len(dropped)} dropped), "
            f"{sum(k == 'bounce' for _, k, _ in events)} bounces; {near}")


STEPS = {"pose": pose, "strokes": strokes, "court": court, "objects": objects}  # step name (jobs.step CHECK) -> fn(filename, progress) -> summary message


def finish(job_id, status, message):
    # cancelling too: a cancel that lands after the last progress write is too late, the result is in place
    sql(f"UPDATE jobs SET status = ?, message = ?, progress = iif(? = 'done', 1, progress), finished_at = {NOW}"
        " WHERE id = ? AND status IN ('running', 'cancelling')", status, message, status, job_id)


def run_job(job):
    print(f"job {job['id']}: {job['step']} {job['filename']}", flush=True)
    t0 = time.monotonic()
    try:
        if os.path.basename(job["filename"]) != job["filename"]:  # the name comes from the DB; never leave data/ or poses/
            raise ValueError(f"not a plain file name: {job['filename']}")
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
    finally:
        free_gpu()


def free_gpu():
    """Give the step's GPU memory back: torch keeps it cached, and an idle worker held 4.8 of the 6 GB."""
    if torch := sys.modules.get("torch"):
        import gc
        gc.collect()
        torch.cuda.empty_cache()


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
        sys.exit(f"another worker is already running on {files.DATA}"
                 f" (the service? systemctl --user stop {SERVICE})")
    return f


def pose_once(args):
    """python -m ricardovsky.worker pose VIDEO: the same engine run as a pose job, on any file, writing -o; no DB (make pose)."""
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker pose", description="Track the near player's body: contract v1 JSON.")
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
    from ricardovsky.engines.pose import pipeline, render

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


def eval_strokes(args):
    """Stage 1 stroke spotting on every labelled video with a pose file, scored against its labels (TLD-0010)."""
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker eval-strokes", description=eval_strokes.__doc__)
    p.add_argument("-o", "--out", help="also write the report here (markdown)")
    a = p.parse_args(args)
    from dataclasses import asdict

    from ricardovsky.engines.strokes.detect import StrokeParams, detect
    from ricardovsky.engines.strokes.evaluate import evaluate

    con = sqlite3.connect(f"file:{db.DB}?mode=ro", uri=True)  # read-only: labels never change here
    con.row_factory = sqlite3.Row
    videos, missing = [], []
    # truth: the best set if it is manual, else the newest manual set; a video with neither is not evaluated (TLD-0012)
    for v in con.execute("""SELECT v.filename, v.fps, p.hand, (SELECT id FROM stroke_sets s WHERE s.video_id = v.id
            AND s.source = 'manual' ORDER BY s.is_best DESC, s.id DESC LIMIT 1) AS truth
            FROM videos v LEFT JOIN players p ON p.id = v.player_id ORDER BY v.filename"""):
        labels = [dict(r) for r in con.execute("SELECT type, start_s, contact_s, end_s FROM strokes WHERE set_id = ?", (v["truth"],))]
        if not labels:
            continue
        path = files.pose_path(v["filename"])
        if not path.is_file():
            missing.append(v["filename"])
            continue
        pred = detect(json.loads(path.read_text()), v["hand"] or "right")
        videos.append({"name": v["filename"], "fps": v["fps"], "labels": labels, "pred": pred})
    con.close()
    report = (f"# Stroke spotting, stage 1 (TLD-0010)\n\nParams: `{asdict(StrokeParams())}`\n\n"
              "The thresholds were set while looking at the videos labelled on 2026-12-18, so their numbers are optimistic; "
              "videos labelled later are the honest test.\n\n"
              + (f"No pose file, skipped: {', '.join(missing)}\n\n" if missing else "") + evaluate(videos))
    print(report)
    if a.out:
        files.write_atomic(Path(a.out), report)


SERVICE = "ricardovsky-worker"  # the systemd user unit make deploy installs (TLD-0013)


def unit(checkout, python, data, config=None):
    """The unit file: this checkout's worker in the host .venv, on the absolute data dir, restarted after a crash."""
    def q(s):  # one quoted systemd word: "%" is a specifier, backslash and quote are escapes
        return '"' + str(s).replace("%", "%%").replace("\\", "\\\\").replace('"', '\\"') + '"'
    env = ["PYTHONUNBUFFERED=1", f"RICARDOVSKY_DATA={Path(data).resolve()}"] + ([f"RICARDOVSKY_CONFIG={Path(config).resolve()}"] if config else [])
    return "\n".join([
        "# Written by make deploy (python -m ricardovsky.worker service, TLD-0013); rewritten on every deploy.",
        "[Unit]", "Description=Ricardovsky worker",
        "[Service]", f"WorkingDirectory={str(Path(checkout).resolve()).replace('%', '%%')}", *(f"Environment={q(e)}" for e in env),
        f"ExecStart={q(python)} -m ricardovsky.worker", "Restart=on-failure", "RestartSec=5",
        "[Install]", "WantedBy=default.target", ""])


def service():
    """python -m ricardovsky.worker service: install the unit (if changed) and restart the worker, so new code and settings load."""
    try:
        config.load()  # a bad setting stops the deploy here; [worker] host can only be "local" until phase 2
    except ValueError as e:
        sys.exit(f"worker: {e}")
    path = Path.home() / ".config/systemd/user" / f"{SERVICE}.service"
    text = unit(Path(__file__).parents[3], sys.executable, files.DATA, os.environ.get("RICARDOVSKY_CONFIG"))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text() != text:
        path.write_text(text)
    for cmd in (["daemon-reload"], ["enable", SERVICE], ["restart", SERVICE]):
        try:
            subprocess.run(["systemctl", "--user", *cmd], check=True)
        except (OSError, subprocess.CalledProcessError) as e:  # no systemd, or no user session (e.g. over plain SSH)
            sys.exit(f"worker: systemctl --user {' '.join(cmd)} failed ({e}); run make worker by hand instead")
    print(f"worker: {SERVICE} restarted on {files.DATA.resolve()} (logs: make worker-logs)")
    linger = subprocess.run(["loginctl", "show-user", os.environ.get("USER", ""), "-p", "Linger", "--value"],
                            check=False, capture_output=True, text=True).stdout.strip()  # no answer: print the hint
    if linger != "yes":
        print("worker: it starts when you log in; to start it at boot like the app, run once: sudo loginctl enable-linger $USER")


def settings():
    try:
        return config.pose_params(config.load(), PoseParams)
    except ValueError as e:
        sys.exit(f"worker: {e}")


RACKET_WEIGHTS = "racket-yolo26s-pose.pt"  # in data/models/, written by make train-racket


def train_racket(args):
    """Fine-tune YOLO26-pose on RacketVision's tennis rackets, score it on the test split, keep it for the objects step."""
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker train-racket", description=train_racket.__doc__)
    p.add_argument("--rv", default=str(files.DATA / "datasets" / "racketvision" / "tennis"),
                   help="RacketVision's tennis/ dir: info/*_coco.json and videos/ (default: data/datasets/racketvision/tennis)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--hours", type=float, default=8.0, help="stop after this long at most (default 8)")
    a = p.parse_args(args)
    import shutil

    from ricardovsky.engines.objects import train_racket as t

    ds = files.DATA / "datasets" / "racket-yolo"
    if not (ds / "data.yaml").is_file():
        t.fetch(a.rv)
        print("frames:", t.prepare(a.rv, ds), flush=True)
    best = t.train(ds / "data.yaml", epochs=a.epochs, hours=a.hours, project=str(files.DATA / "models" / "racket-runs"))
    score, per, recall, n = t.pck(best, ds)
    print(f"test: PCK@0.1 {score:.3f} {per}, box recall {recall:.3f} over {n} rackets")
    out = files.DATA / "models" / RACKET_WEIGHTS
    shutil.copy(best, out)
    out.with_suffix(".json").write_text(json.dumps({"pck": score, "per_keypoint": per, "box_recall": recall,
                                                    "rackets": n, "epochs": a.epochs, "hours": a.hours}))
    print("->", out)


def main():
    global PARAMS
    if sys.argv[1:2] == ["pose"]:
        return pose_once(sys.argv[2:])
    if sys.argv[1:2] == ["eval-strokes"]:
        return eval_strokes(sys.argv[2:])
    if sys.argv[1:2] == ["train-racket"]:
        return train_racket(sys.argv[2:])
    if sys.argv[1:2] == ["service"]:
        return service()
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker", description=__doc__.split("\n")[0],
                                epilog="python -m ricardovsky.worker pose -h: one run on a file, no DB")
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
