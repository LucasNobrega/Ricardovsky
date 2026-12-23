"""Worker self-check (TLD-0007) on a temporary data dir, with fake steps: no GPU, no weights. python -m tests.test_worker"""
import json
import os
import tempfile
from pathlib import Path

import numpy as np

DATA = Path(tempfile.mkdtemp())
os.environ["RICARDOVSKY_PATHS_DATA"] = str(DATA)
os.environ["RICARDOVSKY_CONFIG"] = str(DATA / "none.toml")  # defaults, never the checkout's file

from ricardovsky import config
from ricardovsky.app import App
from ricardovsky.engines.pose.params import PoseParams
from ricardovsky.worker import cli
from ricardovsky.worker.steps import PoseStep, Step
from ricardovsky.worker.worker import Worker

db, files = App.get().db, App.get().data

db.migrate()  # the app's job; the worker only checks the version
with db.connect() as con:
    for name in ("a.mp4", "b.mp4", "../escape.mp4", "gone.mp4"):
        con.execute("INSERT INTO videos (filename, fps, duration_s, width, height) VALUES (?, 25, 4, 64, 48)", (name,))
VIDEO = {r["filename"]: r["id"] for r in db.connect().execute("SELECT id, filename FROM videos")}
(DATA / "a.mp4").write_bytes(b"fake video")
POSES = DATA / "poses"
POSES.mkdir()
STEPS = App.get().steps()  # the real steps, with the default algorithms
worker = Worker(App.get(), dict(STEPS))
worker.progress_every_s = 0  # every progress call writes: the tests decide when a cancel lands


class Fn(Step):
    """A fake step from fn(filename, progress)."""

    def __init__(self, fn):
        super().__init__(App.get())
        self.fn = fn

    def run(self, filename, progress):
        return self.fn(filename, progress)


def queue(filename, step="pose"):
    with db.connect() as con:
        return con.execute("INSERT INTO jobs (video_id, step) VALUES (?, ?)", (VIDEO[filename], step)).lastrowid


def job(jid):
    return dict(db.connect().execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone())


def api_cancel(jid):
    """What POST /api/jobs/{id}/cancel does to a running job."""
    with db.connect() as con:
        con.execute("UPDATE jobs SET status = 'cancelling' WHERE id = ? AND status = 'running'", (jid,))


def run_with(step, jid, name="pose"):
    worker.steps[name] = step if isinstance(step, Step) else Fn(step)
    try:
        claimed = worker.claim()
        assert claimed["id"] == jid, (dict(claimed), jid)
        worker.run_job(claimed)
    finally:
        worker.steps[name] = STEPS[name]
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


def test_a_step_without_a_result_stops_its_readers():
    """TLD-0043: with an older pose file in place, the steps queued behind a failed Body pose must not run on it."""
    (POSES / "a.mp4.json").write_text("previous")

    def after(step, fn):
        jids = [queue("a.mp4", s) for s in ("court", "pose", "objects", "strokes")]
        other = queue("b.mp4", "strokes")
        for s, jid in zip(("court", "pose", "objects"), jids):
            run_with(fn if s == step else lambda f, p: "ok", jid, name=s)
            if s == step:
                break
        rest = [(job(j)["status"], job(j)["message"]) for j in jids if job(j)["status"] not in ("done", "failed")]
        assert job(other)["status"] == "queued"
        with db.connect() as con:
            con.execute("UPDATE jobs SET status = 'cancelled' WHERE status = 'queued'")
        return rest

    def broken(filename, progress):
        raise RuntimeError("no")

    def cancelled(filename, progress):
        api_cancel(job_of(filename))
        progress(0.5)

    assert after("court", broken) == [("queued", None)] * 3  # optional: Body pose works without it
    assert after("pose", broken) == [("cancelled", "Body pose failed")] * 2
    assert after("pose", cancelled) == [("cancelled", None)] + [("cancelled", "Body pose was cancelled")] * 2
    assert after("objects", broken) == [("cancelled", "Ball and racket failed")]
    queue("a.mp4"), (late := queue("a.mp4", "objects"))
    worker.claim()
    worker.recover()  # the worker died during Body pose
    assert (job(late)["status"], job(late)["message"]) == ("cancelled", "Body pose failed")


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


def body_pose(people, picks=None, court=False, cut=180):
    """The Body pose job of a.mp4 on 3 s of a 60 fps video (posed on every 2nd frame): the real step, stitcher and
    contract; people: {track id: box}, each standing still until the frame cut."""
    from ricardovsky.domain.geometry import Court
    from ricardovsky.engines.pose.pipeline import PosePipeline
    from ricardovsky.engines.pose.smooth import SavitzkyGolaySmoother
    from ricardovsky.engines.pose.stitch import HeightStitcher

    class Tracker:
        params = PoseParams()

        def version(self):
            return "fake"

        def track(self, video, progress=None, stride=1):
            n = cut // stride
            return ({t: dict.fromkeys(range(n), box) for t, box in people.items()},
                    {(t, i): np.array([[*box[:2], 0.9]] * 17) for t, box in people.items() for i in range(n)}, 180 // stride)

    pipe = PosePipeline(Tracker(), HeightStitcher(PoseParams()), SavitzkyGolaySmoother(PoseParams()))
    pipe.probe = lambda video: (60.0, 180, 1280, 720)
    with db.connect() as con:
        con.execute("DELETE FROM court_shots WHERE video_id = ?", (VIDEO["a.mp4"],))
        if court:
            con.execute("INSERT INTO court_shots (video_id, start_frame, end_frame, keypoints, score) VALUES (?, 0, 180, ?, 1)",
                        (VIDEO["a.mp4"], json.dumps(Court.default(1280, 720).keypoints)))
        con.execute("UPDATE videos SET picks = ? WHERE id = ?", (picks and json.dumps(picks), VIDEO["a.mp4"]))
    return run_with(PoseStep(App.get(), pipe), queue("a.mp4"))


PLAYER, FAR = (300, 500, 100, 250), (640, 200, 30, 70)


def test_failed_selection_keeps_previous_file():
    """A selection on nobody fails the job, says which and what to do, and leaves the earlier pose file. With a court
    too: its far track is there with no far player in it, and once let an empty file through."""
    (POSES / "a.mp4.json").write_text("previous")
    for court in (False, True):
        j = body_pose({1: PLAYER}, {"near": [[30, 900, 100]], "far": []}, court)
        assert j["status"] == "failed" and "player selected at 0.50 s: nobody is tracked there: select them again" in j["message"], j
        assert pose_file() == "previous" and no_part()
    j = body_pose({1: PLAYER}, {"near": [], "far": [[30, *FAR[:2]]]})  # nothing selected was followed
    assert j["status"] == "failed" and "far player selected at 0.50 s: needs the court: run Court" in j["message"], j
    j = body_pose({}, court=True)  # nobody in the picture, nobody selected
    assert j["status"] == "failed" and "no player found in any frame" in j["message"], j
    assert pose_file() == "previous" and no_part()


def test_partly_followed_selection_is_reported():
    """One selection on the player (on the last frame), one on nobody, a far one without a court: done, and said so."""
    j = body_pose({1: PLAYER}, {"near": [[179, *PLAYER[:2]], [30, 900, 100]], "far": [[12, *FAR[:2]]]})
    assert j["status"] == "done" and j["message"].startswith("90/90 frames (100%, posed 1 in 2") and "lost" not in j["message"], j
    assert "NOT followed: player selected at 0.50 s: nobody" in j["message"], j
    assert "far player selected at 0.20 s: needs the court" in j["message"], j
    assert json.loads(pose_file())["params"]["picks_missed"] == {"near": [[30, 900, 100]], "far": [[12, *FAR[:2]]]}
    j = body_pose({1: PLAYER, 2: FAR}, {"near": [[30, *PLAYER[:2]]], "far": [[30, *FAR[:2]]]}, court=True)
    assert j["status"] == "done" and "NOT followed" not in j["message"] and "far player in 90 frames" in j["message"], j


def test_a_lost_player_is_reported():
    """A selection is followed to a camera cut and not after it: the job says how long the player is lost and from when."""
    j = body_pose({1: PLAYER}, {"near": [[30, *PLAYER[:2]]], "far": []}, cut=60)
    assert j["status"] == "done" and j["message"].startswith("30/90 frames (33%"), j
    assert "player lost for 2 s in 1 place, the longest from 0.98 s: if they are in the picture, select them again" in j["message"], j
    j = body_pose({1: PLAYER}, cut=60)  # automatic: the same fact, but one selection would turn the automatic choice off
    assert "no player for 2 s in 1 place, the longest from 0.98 s" in j["message"] and "select" not in j["message"], j


def test_steps_refuse_an_empty_pose():
    """A pose file with nobody in it, from an earlier version: Ball and racket and Strokes say so instead of running."""
    nobody = [[None] * 17] * 100
    (POSES / "a.mp4.json").write_text(json.dumps({"fps": 25, "frames": 100, "raw": nobody, "smooth": nobody, "far": None}))
    for step in ("objects", "strokes"):
        j = run_with(STEPS[step], queue("a.mp4", step), step)
        assert j["status"] == "failed" and "the pose file has no player in any frame" in j["message"], j
    assert not files.objects_path("a.mp4").exists()
    assert not db.connect().execute("SELECT 1 FROM stroke_sets WHERE video_id = ?", (VIDEO["a.mp4"],)).fetchone()


def test_strokes_step_adds_an_auto_set():
    """TLD-0012: each run of the strokes step is a new auto stroke set, with its params; nothing is overwritten."""
    from ricardovsky.engines.strokes.rules import StrokeParams
    from tests.test_strokes import body, move, pose

    p = body()
    p[:, 10, 0] = move(560, 960)  # one forehand, contact at frame 50
    p[:, 10, 1] = move(470, 330)
    (POSES / "b.mp4.json").write_text(json.dumps(pose(p)))
    j1 = run_with(STEPS["strokes"], queue("b.mp4", "strokes"), "strokes")
    assert (j1["status"], j1["message"].split(" in ")[0]) == ("done", "1 stroke"), j1
    with db.connect() as con:  # a second run, a second set (renamed: both runs land in the same second)
        con.execute("UPDATE stroke_sets SET name = 'older' WHERE video_id = ?", (VIDEO["b.mp4"],))
    assert run_with(STEPS["strokes"], queue("b.mp4", "strokes"), "strokes")["status"] == "done"
    sets = db.connect().execute("SELECT id, source, params, is_best FROM stroke_sets WHERE video_id = ? ORDER BY id",
                                (VIDEO["b.mp4"],)).fetchall()
    assert [(r["source"], r["is_best"]) for r in sets] == [("auto", 0), ("auto", 0)]  # a run is never made best on its own
    assert json.loads(sets[0]["params"])["min_speed"] == StrokeParams().min_speed
    assert json.loads(sets[0]["params"])["spotter"] == "learned"  # TLD-0032: the set says what made it
    [s] = db.connect().execute("SELECT type, contact_s, score FROM strokes WHERE set_id = ?", (sets[1]["id"],)).fetchall()
    assert s["type"] == "forehand" and abs(s["contact_s"] - 2.0) <= 0.04 and s["score"] > 0, dict(s)

    # TLD-0035: the near half's person 1 at the contact, and Details says the player is person 0: their stroke dropped
    (POSES / "b.mp4.json").write_text(json.dumps({**pose(p), "people": [[0, 39, 0], [40, 99, 1]]}))
    rename = "UPDATE stroke_sets SET name = name || id WHERE video_id = ?"  # each run's set has a name of its own
    with db.connect() as con:
        con.execute(rename, (VIDEO["b.mp4"],))
    assert run_with(STEPS["strokes"], queue("b.mp4", "strokes"), "strokes")["message"].startswith("1 stroke")  # not set
    with db.connect() as con:
        con.execute("UPDATE videos SET player_person = 0 WHERE id = ?", (VIDEO["b.mp4"],))
        con.execute(rename, (VIDEO["b.mp4"],))
    j = run_with(STEPS["strokes"], queue("b.mp4", "strokes"), "strokes")
    assert j["message"].startswith("0 strokes") and j["message"].endswith("1 by the opponent dropped"), j

    jid = queue("a.mp4", "strokes")  # no pose file: failed, no set
    (POSES / "a.mp4.json").unlink(missing_ok=True)
    assert run_with(STEPS["strokes"], jid, "strokes")["message"].startswith("FileNotFoundError: no pose file yet")
    assert not db.connect().execute("SELECT 1 FROM stroke_sets WHERE video_id = ?", (VIDEO["a.mp4"],)).fetchone()


def test_court_is_optional_for_pose():
    """The pose step hints at Court only when it never ran: a court run that found nothing is no reason to nag."""
    from ricardovsky.worker.steps import court_note

    assert court_note([]).startswith("; Court not run (optional")
    assert court_note([(0, 10, None)]) == "" and court_note([(0, 10, [[0, 0]] * 4)]) == ""


def test_court_step_keeps_edited_shots():
    """TLD-0014: the court step stores a shot per camera shot; a re-run replaces the auto ones and keeps the edited."""
    import cv2
    import numpy as np

    from tests.test_court import H, W, frame
    out = cv2.VideoWriter(str(DATA / "b.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for i in range(10):
        out.write(frame(seed=i))
    for _ in range(5):
        out.write(np.full((H, W, 3), (60, 120, 200), np.uint8))  # a close-up: no court
    out.release()
    j = run_with(STEPS["court"], queue("b.mp4", "court"), "court")
    assert (j["status"], j["message"]) == ("done", "court in 1/2 shots"), j

    def shots():
        return [tuple(r) for r in db.connect().execute("SELECT start_frame, end_frame, keypoints IS NOT NULL, edited FROM court_shots"
                                                       " WHERE video_id = ? ORDER BY start_frame", (VIDEO["b.mp4"],))]
    assert shots() == [(0, 10, 1, 0), (10, 15, 0, 0)]
    with db.connect() as con:  # the owner removes the court of the first shot
        con.execute("UPDATE court_shots SET keypoints = NULL, edited = 1 WHERE video_id = ? AND start_frame = 0", (VIDEO["b.mp4"],))
    j = run_with(STEPS["court"], queue("b.mp4", "court"), "court")
    assert j["message"] == "court in 1/2 shots, 1 edited kept" and shots() == [(0, 10, 0, 1), (10, 15, 0, 0)], (j, shots())
    (DATA / "b.mp4").unlink()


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
    worker.progress_every_s = 60
    try:
        progress = worker.reporter(jid)
        progress(0.1)  # first call writes
        progress(0.5)  # within the interval: skipped
        assert job(jid)["progress"] == 0.1
        progress(1.0)  # completion always writes
        assert job(jid)["progress"] == 1
    finally:
        worker.progress_every_s = 0
    worker.finish(jid, "done", "ok")


def test_bad_pose_setting_stops_the_worker():
    os.environ["RICARDOVSKY_POSE_CONF"] = "1.5"
    config.load.cache_clear()
    try:
        cli.settings()
        raise AssertionError("started with pose.conf = 1.5")
    except SystemExit as e:
        assert str(e) == "worker: RICARDOVSKY_POSE_CONF: pose.conf = 1.5: expected 0 < conf <= 1", e
    finally:
        del os.environ["RICARDOVSKY_POSE_CONF"]
        config.load.cache_clear()
    assert cli.settings() == PoseParams()


def test_service_unit():
    """TLD-0013: the systemd unit make deploy installs: absolute paths, quoted where systemd parses quotes, % escaped.
    It runs from the checkout, so the worker reads the same ricardovsky.toml and [paths] as make (TLD-0020)."""
    text = cli.unit("/home/u/my 100% repo", "/home/u/my 100% repo/.venv/bin/python", "/home/u/cfg.toml")
    lines = text.splitlines()
    for line in ["WorkingDirectory=/home/u/my 100%% repo", 'Environment="RICARDOVSKY_CONFIG=/home/u/cfg.toml"',
                 'ExecStart="/home/u/my 100%% repo/.venv/bin/python" -m ricardovsky.worker',
                 'Environment="PYTHONUNBUFFERED=1"', "Restart=on-failure", "WantedBy=default.target"]:
        assert line in lines, (line, text)
    assert "RICARDOVSKY_CONFIG" not in cli.unit("/c", "/c/py") and "RICARDOVSKY_PATHS" not in text


def test_single_worker():
    held = worker.lock()
    try:
        worker.lock()
        raise AssertionError("a second worker got the lock")
    except SystemExit as e:
        assert "already running" in str(e)
    held.close()  # the first worker exits (or dies): the next one starts
    worker.lock().close()
    files.heartbeat.unlink()



def test_engines_from_settings():
    """TLD-0015: each engine section builds the implementations it names, with its parameters; a wrong name or
    parameter stops the start naming its key."""
    import dataclasses
    import tomllib

    from ricardovsky import registry

    example = tomllib.loads((Path(__file__).parent.parent / "ricardovsky.example.toml").read_text())
    for section, keys in config.ENGINES.items():
        built = App.get().engines(section)
        for key, (kind, default) in keys.items():
            assert type(built[key]) is registry.lookup(kind, default), (section, key)
        defaults = {f.name: f.default for e in built.values() for f in dataclasses.fields(e.Params)}
        flat = {k: v for k, v in example[section].items() if k not in keys and not isinstance(v, dict)}
        assert flat == defaults, section  # the example lists them all; its tables are checked when built
    cases = [("court", {"RICARDOVSKY_COURT_MIN_SCORE": "0.8"}, None),
             ("court", {"RICARDOVSKY_COURT_DETECTOR": "hough"},
              "RICARDOVSKY_COURT_DETECTOR: court.detector = 'hough': expected one of 'line_fit'"),
             ("ball", {"RICARDOVSKY_BALL_THR": "high"}, "RICARDOVSKY_BALL_THR: ball.thr = 'high': expected float"),
             ("strokes", {"RICARDOVSKY_STROKES_SPEED": "9"}, "RICARDOVSKY_STROKES_SPEED: unknown setting strokes.speed")]
    for section, env, msg in cases:
        os.environ.update(env)
        config.load.cache_clear()
        try:
            built = App.get().engines(section)
            assert msg is None, f"built with {env}"
            assert built["detector"].params.min_score == 0.8
        except config.ConfigError as e:
            assert str(e) == msg, e
        finally:
            for k in env:
                del os.environ[k]
            config.load.cache_clear()


def test_switching_an_implementation_keeps_the_others_settings():
    """TLD-0032: a flat key only an unselected implementation has is kept; [section.name] is one implementation's own,
    over the file's flat keys, under the env; every table is checked, selected or not."""
    toml = DATA / "switch.toml"

    def racket(text, **env):
        toml.write_text(text)
        os.environ.update(RICARDOVSKY_CONFIG=str(toml), **env)
        config.load.cache_clear()
        try:
            return App.get().engines("racket")["tracker"].params
        except config.ConfigError as e:
            return str(e)
        finally:
            os.environ["RICARDOVSKY_CONFIG"] = str(DATA / "none.toml")
            for k in env:
                del os.environ[k]
            config.load.cache_clear()

    both = '[racket]\ntracker = "{}"\nsmooth = 2.0\nmax_gap_s = 0.2\n[racket.interp]\nmax_gap_s = 0.5\n[racket.held]\nreject = 0.5\n'
    assert racket(both.format("interp")).max_gap_s == 0.5  # its table over the shared flat key; held's smooth kept
    held = racket(both.format("held"))
    assert (held.smooth, held.max_gap_s, held.reject) == (2.0, 0.2, 0.5)
    assert racket(both.format("interp"), RICARDOVSKY_RACKET_MAX_GAP_S="0.1").max_gap_s == 0.1  # the env wins
    assert racket('[racket]\nsmoth = 2.0\n') == f"{toml}: unknown setting racket.smoth"
    assert racket('[racket.interp]\nsmooth = 2.0\n') == f"{toml}: unknown setting racket.interp.smooth"  # unselected
    assert racket('[racket.kalman]\nq = 1.0\n').startswith(f"{toml}: [racket.kalman]: not an implementation of [racket]")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    assert db.connect().execute("SELECT count(*) FROM jobs WHERE status IN ('queued', 'running', 'cancelling')").fetchone()[0] == 0
    print("ok")
