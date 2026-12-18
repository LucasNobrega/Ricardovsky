"""Worker self-check (TLD-0007) on a temporary data dir, with fake steps: no GPU, no weights. python -m tests.test_worker"""
import json
import os
import tempfile
from pathlib import Path

DATA = Path(tempfile.mkdtemp())
os.environ["RICARDOVSKY_DATA"] = str(DATA)
os.environ["RICARDOVSKY_CONFIG"] = str(DATA / "none.toml")  # defaults, never the checkout's file

import worker.__main__ as worker
from shared import config, db, files

db.migrate()  # the app's job; the worker only checks the version
with db.connect() as con:
    for name in ("a.mp4", "b.mp4", "../escape.mp4", "gone.mp4"):
        con.execute("INSERT INTO videos (filename, fps, duration_s, width, height) VALUES (?, 25, 4, 64, 48)", (name,))
VIDEO = {r["filename"]: r["id"] for r in db.connect().execute("SELECT id, filename FROM videos")}
(DATA / "a.mp4").write_bytes(b"fake video")
POSES = DATA / "poses"
POSES.mkdir()
worker.PROGRESS_EVERY_S = 0  # every progress call writes: the tests decide when a cancel lands


def queue(filename, step="pose"):
    with db.connect() as con:
        return con.execute("INSERT INTO jobs (video_id, step) VALUES (?, ?)", (VIDEO[filename], step)).lastrowid


def job(jid):
    return dict(db.connect().execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone())


def api_cancel(jid):
    """What POST /api/jobs/{id}/cancel does to a running job."""
    with db.connect() as con:
        con.execute("UPDATE jobs SET status = 'cancelling' WHERE id = ? AND status = 'running'", (jid,))


def run_with(step, jid):
    worker.STEPS["pose"] = step
    try:
        claimed = worker.claim()
        assert claimed["id"] == jid, (dict(claimed), jid)
        worker.run_job(claimed)
    finally:
        worker.STEPS["pose"] = worker.pose
    return job(jid)


def test_claim_oldest_first():
    j1, j2 = queue("a.mp4"), queue("b.mp4")
    c1 = worker.claim()
    assert (c1["id"], c1["step"], c1["filename"]) == (j1, "pose", "a.mp4")
    assert job(j1)["status"] == "running" and job(j1)["started_at"] and job(j2)["status"] == "queued"
    assert worker.claim()["id"] == j2 and worker.claim() is None
    for j in (j1, j2):
        worker.finish(j, "done", "ok")


def test_startup_recovery():
    j1, j2 = queue("a.mp4"), queue("b.mp4")
    worker.claim(), worker.claim()  # a dead worker's jobs: one running, one being cancelled
    api_cancel(j2)
    (POSES / "dead.mp4.json.part").write_text("{")  # a killed worker's half-written file
    worker.recover()
    assert (job(j1)["status"], job(j1)["message"]) == ("failed", "worker restarted") and job(j1)["finished_at"]
    assert job(j2)["status"] == "cancelled" and job(j2)["finished_at"]
    assert not list(POSES.glob("*.part"))


def fake_pose(filename, progress, frames=10, cancel_at=None, fail_at=None):
    """Same shape as worker.pose: frames with progress, then the atomic write."""
    jid = job_of(filename)
    for i in range(frames):
        if i == cancel_at:
            api_cancel(jid)
        if i == fail_at:
            raise RuntimeError("unreadable frame")
        progress(i / frames)
    if cancel_at == frames:  # cancel after the frames, before the result replaces the old file
        api_cancel(jid)
    files.write_atomic(POSES / f"{filename}.json", json.dumps({"new": True}), lambda: progress(1.0))
    return f"{frames}/{frames} frames, 0 id switches"


def job_of(filename):
    return db.connect().execute("SELECT id FROM jobs WHERE video_id = ? AND status IN ('running', 'cancelling')",
                                (VIDEO[filename],)).fetchone()[0]


def pose_file():
    return (POSES / "a.mp4.json").read_text()


def no_part():
    return list(POSES.glob("*.part")) == []


def test_done_writes_atomically():
    (POSES / "a.mp4.json").unlink(missing_ok=True)
    j = run_with(fake_pose, queue("a.mp4"))
    assert (j["status"], j["progress"], j["message"]) == ("done", 1, "10/10 frames, 0 id switches"), j
    assert j["finished_at"] and pose_file() == '{"new": true}' and no_part()


def test_cancel_mid_run_keeps_previous_file():
    for cancel_at in (3, 10):  # during the frames, and after the .part is written
        (POSES / "a.mp4.json").write_text("previous")
        j = run_with(lambda f, p, c=cancel_at: fake_pose(f, p, cancel_at=c), queue("a.mp4"))
        assert j["status"] == "cancelled" and j["finished_at"], (cancel_at, j)
        assert j["progress"] == (0.2 if cancel_at == 3 else 0.9), j  # the last write before the cancel
        assert pose_file() == "previous" and no_part(), cancel_at


def test_failure_keeps_previous_file():
    (POSES / "a.mp4.json").write_text("previous")
    j = run_with(lambda f, p: fake_pose(f, p, fail_at=5), queue("a.mp4"))
    assert (j["status"], j["message"]) == ("failed", "RuntimeError: unreadable frame") and j["finished_at"], j
    assert pose_file() == "previous" and no_part()
    # the real step refuses a name that leaves data/, and a file that is gone, before loading any model
    for name, msg in [("../escape.mp4", "ValueError: not a plain file name"), ("gone.mp4", "FileNotFoundError")]:
        jid = queue(name)
        worker.run_job(worker.claim())
        assert job(jid)["status"] == "failed" and job(jid)["message"].startswith(msg), job(jid)


def test_ctrl_c_fails_the_job():
    def interrupted(filename, progress):
        raise KeyboardInterrupt
    try:
        run_with(interrupted, jid := queue("a.mp4"))
        raise AssertionError("KeyboardInterrupt swallowed")
    except KeyboardInterrupt:
        pass
    assert (job(jid)["status"], job(jid)["message"]) == ("failed", "worker stopped")


def test_progress_is_throttled():
    jid = queue("a.mp4")
    worker.claim()
    worker.PROGRESS_EVERY_S = 60
    try:
        progress = worker.reporter(jid)
        progress(0.1)  # first call writes
        progress(0.5)  # within the interval: skipped
        assert job(jid)["progress"] == 0.1
        progress(1.0)  # completion always writes
        assert job(jid)["progress"] == 1
    finally:
        worker.PROGRESS_EVERY_S = 0
    worker.finish(jid, "done", "ok")


def test_bad_pose_setting_stops_the_worker():
    os.environ["RICARDOVSKY_POSE_CONF"] = "1.5"
    config.load.cache_clear()
    try:
        worker.settings()
        raise AssertionError("started with pose.conf = 1.5")
    except SystemExit as e:
        assert str(e) == "worker: RICARDOVSKY_POSE_CONF: pose.conf = 1.5: expected 0 < conf <= 1", e
    finally:
        del os.environ["RICARDOVSKY_POSE_CONF"]
        config.load.cache_clear()
    assert worker.settings() == worker.PoseParams()


def test_single_worker():
    held = worker.lock()
    try:
        worker.lock()
        raise AssertionError("a second worker got the lock")
    except SystemExit as e:
        assert "already running" in str(e)
    held.close()  # the first worker exits (or dies): the next one starts
    worker.lock().close()
    files.HEARTBEAT.unlink()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    assert db.connect().execute("SELECT count(*) FROM jobs WHERE status IN ('queued', 'running', 'cancelling')").fetchone()[0] == 0
    print("ok")
