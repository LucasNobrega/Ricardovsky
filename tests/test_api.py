"""API self-check (TLD-0002, 0005, 0006, 0007) on a temporary data dir: python -m tests.test_api"""
import json
import os
import sqlite3
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

DATA = Path(tempfile.mkdtemp()) / "data"  # missing on purpose: startup must create it
VIDEOS = DATA.parent / "videos"  # TLD-0020: the videos in their own folder, as on a big disk
VIDEOS.mkdir()
os.environ["RICARDOVSKY_PATHS_DATA"] = str(DATA)
os.environ["RICARDOVSKY_PATHS_VIDEOS"] = str(VIDEOS)
os.environ["RICARDOVSKY_CONFIG"] = str(DATA.parent / "none.toml")  # defaults, never the checkout's file

from fastapi.testclient import TestClient

from ricardovsky import config
from ricardovsky.api import services
from ricardovsky.api.main import app
from ricardovsky.app import App

db, files = App.get().db, App.get().data


def make_clip(path, fps=10, frames=20, size=(64, 48)):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        out.write(np.full((size[1], size[0], 3), i * 10, np.uint8))
    out.release()


def test_api():
    with TestClient(app) as c:
        # empty data dir: schema created, latest version, no videos
        assert DATA.is_dir()
        assert db.connect().execute("PRAGMA user_version").fetchone()[0] == len(db.migrations) == 12
        assert c.get("/api/videos").json() == []

        # the two pages (TLD-0005)
        for page, marker in [("/", 'src="/static/js/home.js"'), ("/label", 'src="/static/js/label.js"'),
                             ("/training", 'src="/static/js/training.js"'), ("/review", 'src="/static/js/review.js"')]:
            r = c.get(page)
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/html") and marker in r.text, page
            assert r.headers["cache-control"] == "no-cache", page  # a deploy reaches the browser on the next load
        assert c.get("/static/js/panels/strokes.js").headers["cache-control"] == "no-cache"

        # the pages' settings (TLD-0008): exactly the allowlist, no paths or pose internals
        assert c.get("/api/config").json() == {"ui": config.DEFAULTS["ui"], "upload": config.DEFAULTS["upload"]}

        # dropping a video in makes it appear with its metadata
        make_clip(VIDEOS / "test-clip.mp4")
        (VIDEOS / "notes.txt").write_text("not a video")
        [v] = c.get("/api/videos").json()
        assert v["filename"] == "test-clip.mp4" and v["exists"] and v["stroke_count"] == 0 and v["best_set_id"] is None
        assert v["fps"] == 10 and v["duration_s"] == 2 and (v["width"], v["height"]) == (64, 48)
        assert v["player"] is None and v["hand"] is None
        vid = v["id"]

        # metadata: player created by name, hand on the player, ISO date checked
        r = c.patch(f"/api/videos/{vid}", json={"player": "Test Player", "hand": "right", "played_on": "2013-03-17"})
        assert r.status_code == 200, r.text
        assert (r.json()["player"], r.json()["hand"], r.json()["played_on"]) == ("Test Player", "right", "2013-03-17")
        r = c.patch(f"/api/videos/{vid}", json={"tournament": "Test Open"})
        assert r.json()["tournament"] == "Test Open" and r.json()["player"] == "Test Player"  # partial update
        r = c.patch(f"/api/videos/{vid}", json={"camera": "side"})  # the camera's view: set, kept, cleared
        assert r.json()["camera"] == "side" and r.json()["tournament"] == "Test Open"
        assert c.get("/api/videos").json()[0]["camera"] == "side"
        assert c.patch(f"/api/videos/{vid}", json={"camera": None}).json()["camera"] is None
        assert c.patch(f"/api/videos/{vid}", json={"player_person": 1}).json()["player_person"] == 1  # TLD-0035
        assert c.patch(f"/api/videos/{vid}", json={"player_person": 2}).status_code == 422
        assert c.patch(f"/api/videos/{vid}", json={"camera": "top"}).status_code == 422  # the request's own check
        for bad in ({"played_on": "17/03/2013"}, {"hand": "both"}):
            r = c.patch(f"/api/videos/{vid}", json=bad)
            assert r.status_code == 422 and isinstance(r.json()["detail"], str), r.text
        assert c.patch("/api/videos/999", json={}).status_code == 404

        # picked players (#49): stored, shown with the video, checked against its frames and picture, cleared
        assert v["picks"] == {"near": [], "far": []}
        r = c.put(f"/api/videos/{vid}/picks", json={"near": [[5, 32.0, 40.5]], "far": []})
        assert r.status_code == 200 and r.json()["picks"] == {"near": [[5, 32.0, 40.5]], "far": []}, r.text
        assert c.get("/api/videos").json()[0]["picks"]["near"] == [[5, 32.0, 40.5]]
        for bad in ({"near": [[20, 1, 1]]}, {"far": [[0, 64, 1]]}, {"near": [[0, 1]]}):  # frame 20 of 20, x = width
            assert c.put(f"/api/videos/{vid}/picks", json=bad).status_code == 422, bad
        assert c.put(f"/api/videos/{vid}/picks", json={}).json()["picks"] == {"near": [], "far": []}
        with db.connect() as con:
            assert con.execute("SELECT picks FROM videos WHERE id = ?", (vid,)).fetchone()[0] is None

        # the camera check (#50): a few frames fitted, here a clip with no court in it
        r = c.get(f"/api/videos/{vid}/framing")
        assert r.status_code == 200 and r.json()["verdict"] == "no_court" and r.json()["frames"] == 5, r.text
        assert c.get("/api/videos/999/framing").status_code == 404

        sets = check_stroke_sets(c, vid)

        # strokes: create, list in time order, partial update, delete
        url = f"/api/stroke-sets/{sets}/strokes"
        r = c.post(url, json={"type": "forehand", "start_s": 1.0, "end_s": 1.8, "contact_s": 1.4})
        assert r.status_code == 201, r.text
        s1 = r.json()
        assert s1 == {"id": s1["id"], "type": "forehand", "start_s": 1.0, "end_s": 1.8, "contact_s": 1.4, "notes": None}
        s0 = c.post(url, json={"type": "serve", "start_s": 0, "end_s": 0.9}).json()
        assert [s["id"] for s in c.get(url).json()] == [s0["id"], s1["id"]]
        r = c.patch(f"/api/strokes/{s1['id']}", json={"type": "backhand", "notes": "late"})
        assert (r.json()["type"], r.json()["notes"], r.json()["start_s"]) == ("backhand", "late", 1.0)
        assert c.get("/api/videos").json()[0]["stroke_count"] == 2

        # invalid strokes -> 422 with a readable message
        for bad, msg in [
            ({"type": "forehand", "start_s": 2, "end_s": 1}, "end_after_start"),
            ({"type": "forehand", "start_s": 1, "end_s": 1}, "end_after_start"),
            ({"type": "forehand", "start_s": 1, "end_s": 2, "contact_s": 2.5}, "contact_inside_window"),
            ({"type": "slice", "start_s": 1, "end_s": 2}, "unknown_stroke_type"),
        ]:
            r = c.post(url, json=bad)
            assert r.status_code == 422 and msg in r.json()["detail"], r.text
        inf = '{"type": "serve", "start_s": 0, "end_s": Infinity}'
        r = c.post(url, content=inf, headers={"content-type": "application/json"})
        assert r.status_code == 422, r.text  # json.loads accepts Infinity; it must not reach the DB
        r = c.patch(f"/api/strokes/{s1['id']}", json={"end_s": 0.5})
        assert r.status_code == 422 and "end_after_start" in r.json()["detail"], r.text
        assert c.post("/api/stroke-sets/999/strokes", json={"type": "serve", "start_s": 0, "end_s": 1}).status_code == 404

        assert c.delete(f"/api/strokes/{s0['id']}").status_code == 204
        assert c.delete(f"/api/strokes/{s0['id']}").status_code == 404

        # file: full, and Range -> 206 so the browser can seek
        size = (VIDEOS / "test-clip.mp4").stat().st_size
        r = c.get(f"/api/videos/{vid}/file")
        assert r.status_code == 200 and len(r.content) == size
        r = c.get(f"/api/videos/{vid}/file", headers={"Range": "bytes=0-9"})
        assert r.status_code == 206 and len(r.content) == 10 and r.headers["content-range"] == f"bytes 0-9/{size}"

        # pose (TLD-0006): 404 with the make hint until the pose engine has written poses/<filename>.json
        r = c.get(f"/api/videos/{vid}/pose")
        assert r.status_code == 404 and r.json()["detail"] == "no pose yet: make pose VIDEO=data/test-clip.mp4", r.text
        assert c.get("/api/videos").json()[0]["has_pose"] is False
        (DATA / "poses").mkdir()
        pose = '{"version": 1, "video": "test-clip.mp4", "fps": 10, "frames": 20, "smooth": [[[1.5, 2], null]]}'
        (DATA / "poses" / "test-clip.mp4.json").write_text(pose)
        r = c.get(f"/api/videos/{vid}/pose")
        assert r.status_code == 200 and r.headers["content-type"] == "application/json" and r.text == pose, r.text
        assert c.get("/api/videos").json()[0]["has_pose"] is True  # make pose leaves no job; Home and the panel still see it
        assert c.get("/api/videos/999/pose").status_code == 404
        # a filename that climbs out of poses/ is refused even when the target exists
        (DATA / "secret.mp4.json").write_text("{}")
        with db.connect() as con:
            bad = con.execute("INSERT INTO videos (filename, fps, duration_s, width, height) VALUES ('../secret.mp4', 10, 2, 64, 48)").lastrowid
        r = c.get(f"/api/videos/{bad}/pose")
        assert r.status_code == 404 and "no pose yet" in r.json()["detail"], r.text
        with db.connect() as con:
            con.execute("DELETE FROM videos WHERE id = ?", (bad,))

        check_jobs(c, vid)
        check_run_all(c, vid)
        check_court(c, vid)
        check_upload(c)

        # the videos folder gone (its disk not mounted): the library still lists them, as missing (TLD-0020)
        VIDEOS.rename(DATA.parent / "unmounted")
        listed = c.get("/api/videos").json()
        assert listed and not any(v["exists"] for v in listed), listed
        (DATA.parent / "unmounted").rename(VIDEOS)

        # file gone from disk: row and labels stay, exists=false
        (VIDEOS / "test-clip.mp4").rename(VIDEOS / "moved.bin")
        v = c.get("/api/videos").json()[0]
        assert not v["exists"] and v["stroke_count"] == 1
        assert c.get(f"/api/videos/{vid}/file").status_code == 404

    # restart: migration is a no-op, data kept
    db.migrate()
    con = db.connect()
    assert con.execute("PRAGMA user_version").fetchone()[0] == len(db.migrations)
    assert con.execute("SELECT count(*) FROM strokes").fetchone()[0] == 1

    # FK rules: a player with videos can't be deleted; deleting a video deletes its strokes
    try:
        with con:
            con.execute("DELETE FROM players")
        raise AssertionError("player with videos was deleted")
    except sqlite3.IntegrityError:
        pass
    with con:
        con.execute("DELETE FROM videos WHERE id = ?", (vid,))
    assert con.execute("SELECT count(*) FROM strokes").fetchone()[0] == 0  # through its stroke sets
    assert con.execute("SELECT count(*) FROM stroke_sets WHERE video_id = ?", (vid,)).fetchone()[0] == 0
    assert con.execute("SELECT count(*) FROM jobs WHERE video_id = ?", (vid,)).fetchone()[0] == 0  # run history goes too
    assert con.execute("SELECT count(*) FROM court_shots WHERE video_id = ?", (vid,)).fetchone()[0] == 0
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []
    assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def check_court(c, vid):
    """TLD-0014: the shots the court step stored; an edit re-fits a whole court; reset, place, remove; bad bodies."""

    from ricardovsky.domain import court
    from ricardovsky.domain.geometry import Court
    r = c.get(f"/api/videos/{vid}/court")
    assert r.status_code == 200 and r.json() == {"points": [n for n, _, _ in court.POINTS], "lines": [list(x) for x in court.LINES], "shots": []}
    auto = Court.default(64, 48).keypoints
    with db.connect() as con:
        con.execute("INSERT INTO court_shots (video_id, start_frame, end_frame, auto, keypoints, score) VALUES (?, 0, 12, ?, ?, 0.9)",
                    (vid, json.dumps(auto), json.dumps(auto)))
        con.execute("INSERT INTO court_shots (video_id, start_frame, end_frame, score) VALUES (?, 12, 20, 0.3)", (vid,))
    first, none = c.get(f"/api/videos/{vid}/court").json()["shots"]
    assert (first["start_frame"], first["end_frame"], first["keypoints"], first["pinned"], first["edited"]) == (0, 12, auto, [], False)
    assert none["keypoints"] is None and none["auto"] is None
    assert none["net"] is None and len(first["net"]["ground"]) == 2  # #24: the division under the net, from the court
    assert (first["glide"], none["glide"]) == (False, False)  # #23: no court after it, so no glide into it

    # 4 pinned points: the court goes exactly through them, the others follow as one court
    moved = [list(p) for p in auto]
    for i, (dx, dy) in zip((0, 1, 2, 3), ((2, 1), (-1, 2), (3, -2), (-2, -1))):
        moved[i] = [auto[i][0] + dx, auto[i][1] + dy]
    r = c.put(f"/api/court-shots/{first['id']}", json={"keypoints": moved, "pinned": [3, 1, 0, 2, 2]})
    assert r.status_code == 200, r.text
    shot = r.json()
    assert shot["edited"] and shot["pinned"] == [0, 1, 2, 3] and shot["auto"] == auto
    assert np.abs(np.array(shot["keypoints"][:4]) - moved[:4]).max() <= 0.05  # rounded to 0.1 px
    assert shot["keypoints"][4:] != auto[4:]
    # one pinned point: the court moves towards it, as a court
    r = c.put(f"/api/court-shots/{first['id']}", json={"keypoints": [auto[0][:1] + [auto[0][1] + 5]] + auto[1:], "pinned": [0]})
    assert r.status_code == 200 and 0 < r.json()["keypoints"][0][1] - auto[0][1] <= 5, r.text

    r = c.post(f"/api/court-shots/{first['id']}/reset")
    assert (r.json()["keypoints"], r.json()["pinned"], r.json()["edited"]) == (auto, [], False)

    # TLD-0017: the feet through the court of their shot, in metres; 404 without a pose file
    pose = files.pose_path("test-clip.mp4")
    before = pose.read_text()
    pose.unlink()
    assert c.get(f"/api/videos/{vid}/court-track").status_code == 404
    x, y = cv2.perspectiveTransform(np.array([[(0, -8)]], float), Court(auto).homography())[0, 0]
    smooth = [[None] * 17 for _ in range(20)]
    smooth[1][15] = smooth[1][16] = smooth[13][15] = [x, y]  # frame 13: in the shot without a court
    pose.write_text(json.dumps({"fps": 10, "smooth": smooth}))
    r = c.get(f"/api/videos/{vid}/court-track").json()
    assert r["fps"] == 10 and r["lines"] == [list(x) for x in court.LINES] and len(r["points"]) == len(court.POINTS)
    assert np.allclose(r["track"][1], (0, -8), atol=0.01) and r["track"][0] is None and r["track"][13] is None, r["track"]
    assert r["stats"]["seconds"] == 0.1 and r["stats"]["zones_s"]["middle"] == 0.1, r["stats"]  # TLD-0018
    sets = c.get(f"/api/videos/{vid}/stroke-sets").json()
    strokes = c.get(f"/api/stroke-sets/{sets[0]['id']}/strokes").json()
    moves = c.get(f"/api/stroke-sets/{sets[0]['id']}/movement").json()
    assert [m["id"] for m in moves] == [s["id"] for s in strokes] and strokes and {"stance", "split_s", "split_width_m", "split_width_hips"} <= moves[0].keys(), moves
    assert c.get("/api/stroke-sets/999/movement").status_code == 404
    motion = c.get(f"/api/stroke-sets/{sets[0]['id']}/motion").json()  # TLD-0029: the body unseen, no objects file
    assert [m["id"] for m in motion] == [s["id"] for s in strokes] and motion[0]["head_speed"] is None, motion
    assert c.get("/api/stroke-sets/999/motion").status_code == 404
    pose.write_text(before)
    assert c.get("/api/videos/999/court-track").status_code == 404
    r = c.post(f"/api/court-shots/{none['id']}/reset")  # no auto court: a default one to drag into place
    assert r.json()["keypoints"] == auto and r.json()["edited"], r.text
    r = c.put(f"/api/court-shots/{none['id']}", json={"keypoints": None})  # remove
    assert r.json()["keypoints"] is None and r.json()["edited"] and r.json()["pinned"] == []

    collapsed = [[10, 10]] * len(auto)
    for bad, status in [({"keypoints": auto[:3]}, 422), ({"keypoints": auto, "pinned": [14]}, 422), ({"pinned": [0]}, 422),
                        ({"keypoints": collapsed, "pinned": [0, 1, 2, 3]}, 422)]:
        r = c.put(f"/api/court-shots/{first['id']}", json=bad)
        assert r.status_code == status, (bad, r.text)
    assert c.put("/api/court-shots/999", json={"keypoints": None}).status_code == 404
    assert c.post("/api/court-shots/999/reset").status_code == 404
    assert c.get("/api/videos/999/court").status_code == 404


def check_stroke_sets(c, vid):
    """TLD-0012: the first manual set is the best; copy, rename, set best, delete. Returns the best set's id."""
    url = f"/api/videos/{vid}/stroke-sets"
    assert c.get(url).json() == []
    r = c.post(url, json={"name": " Manual "})
    assert r.status_code == 201, r.text
    m = r.json()
    assert m == {"id": m["id"], "video_id": vid, "name": "Manual", "source": "manual", "params": None, "is_best": True,
                 "created_at": m["created_at"], "stroke_count": 0}
    c.post(f"/api/stroke-sets/{m['id']}/strokes", json={"type": "serve", "start_s": 5, "end_s": 6, "contact_s": 5.5})
    r = c.post(url, json={"name": "Manual"})
    assert r.status_code == 422 and "UNIQUE" in r.json()["detail"], r.text
    assert c.post(url, json={"name": "  "}).status_code == 422
    assert c.post("/api/videos/999/stroke-sets", json={"name": "x"}).status_code == 404

    cp = c.post(url, json={"name": "Copy", "copy_from": m["id"]}).json()  # not best: the video has one
    assert (cp["is_best"], cp["stroke_count"]) == (False, 1)
    assert [(s["type"], s["contact_s"]) for s in c.get(f"/api/stroke-sets/{cp['id']}/strokes").json()] == [("serve", 5.5)]
    assert [x["id"] for x in c.get(url).json()] == [cp["id"], m["id"]]  # newest first

    r = c.patch(f"/api/stroke-sets/{cp['id']}", json={"name": "Fixed", "is_best": True})
    assert (r.json()["name"], r.json()["is_best"]) == ("Fixed", True), r.text
    assert [x["is_best"] for x in c.get(url).json()] == [True, False]  # the old best was cleared
    [v] = c.get("/api/videos").json()
    assert (v["best_set_id"], v["stroke_count"]) == (cp["id"], 1)
    assert c.patch("/api/stroke-sets/999", json={"is_best": True}).status_code == 404

    # deleting the best leaves none; its strokes go with it; the next set made by hand is best again
    assert c.delete(f"/api/stroke-sets/{cp['id']}").status_code == 204
    assert c.delete(f"/api/stroke-sets/{cp['id']}").status_code == 404
    assert c.get(f"/api/stroke-sets/{cp['id']}/strokes").status_code == 404
    assert [x["is_best"] for x in c.get(url).json()] == [False]
    assert c.get("/api/videos").json()[0]["stroke_count"] == 0
    c.delete(f"/api/stroke-sets/{m['id']}")
    best = c.post(url, json={"name": "Manual"}).json()
    assert best["is_best"]

    # a set of another video can't be copied in
    with db.connect() as con:
        other = con.execute("INSERT INTO videos (filename, fps, duration_s, width, height) VALUES ('o.mp4', 10, 2, 64, 48)").lastrowid
    oset = c.post(f"/api/videos/{other}/stroke-sets", json={"name": "Manual"}).json()
    r = c.post(url, json={"name": "Theirs", "copy_from": oset["id"]})
    assert r.status_code == 422 and "another video" in r.json()["detail"], r.text
    with db.connect() as con:
        con.execute("DELETE FROM videos WHERE id = ?", (other,))
    return best["id"]


def set_status(jid, status):
    """Stand-in for the worker, which owns the queued -> running -> done/failed/cancelled moves."""
    with db.connect() as con:
        con.execute("UPDATE jobs SET status = ? WHERE id = ?", (status, jid))


def check_jobs(c, vid):
    url = f"/api/videos/{vid}/jobs"
    assert c.get(url).json() == {"worker_online": False, "jobs": {}}

    r = c.post(url, json={"step": "pose"})
    assert r.status_code == 201, r.text
    j1 = r.json()
    assert j1 == {"id": j1["id"], "video_id": vid, "step": "pose", "status": "queued", "progress": 0,
                  "message": None, "created_at": j1["created_at"], "started_at": None, "finished_at": None}
    r = c.post(url, json={"step": "pose"})  # second Run while one is active
    assert r.status_code == 409 and r.json()["detail"].startswith("one_active_job"), r.text
    r = c.post(url, json={"step": "racket"})
    assert r.status_code == 422 and "unknown_step" in r.json()["detail"], r.text
    assert c.post("/api/videos/999/jobs", json={"step": "pose"}).status_code == 404
    # the ball step's file, served once the step wrote it
    name = next(v["filename"] for v in c.get("/api/videos").json() if v["id"] == vid)
    pose = files.pose_path(name)
    assert c.get(f"/api/videos/{vid}/objects").status_code == 404
    files.objects.mkdir(exist_ok=True)
    files.objects_path(name).write_text('{"version": 1}')
    assert c.get(f"/api/videos/{vid}/objects").json() == {"version": 1}
    files.objects_path(name).unlink()
    assert c.get("/api/videos/999/jobs").status_code == 404

    # cancel a queued job: cancelled at once, and the slot is free again
    r = c.post(f"/api/jobs/{j1['id']}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelled" and r.json()["finished_at"], r.text
    assert c.post(f"/api/jobs/{j1['id']}/cancel").status_code == 409  # already finished
    assert c.get(url).json()["jobs"]["pose"]["status"] == "cancelled"

    # the ball step reads the pose file: refused with neither the file nor a Body pose on its way (TLD-0043)
    pose.rename(pose.with_suffix(".hidden"))
    r = c.post(url, json={"step": "objects"})
    assert r.status_code == 409 and "Body pose" in r.json()["detail"], r.text
    pose.with_suffix(".hidden").rename(pose)

    # cancel a running job: cancelling (the worker stops it), still active, cancelling twice is harmless
    j2 = c.post(url, json={"step": "pose"}).json()
    set_status(j2["id"], "running")
    r = c.post(f"/api/jobs/{j2['id']}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelling" and r.json()["finished_at"] is None, r.text
    assert c.post(f"/api/jobs/{j2['id']}/cancel").json()["status"] == "cancelling"
    assert c.post(url, json={"step": "pose"}).status_code == 409  # cancelling still holds the slot
    set_status(j2["id"], "cancelled")

    # finished jobs can't be cancelled; latest per step is the newest run
    j3 = c.post(url, json={"step": "pose"}).json()
    for status in ("done", "failed"):
        set_status(j3["id"], status)
        r = c.post(f"/api/jobs/{j3['id']}/cancel")
        assert r.status_code == 409 and status in r.json()["detail"], r.text
    assert c.get(url).json()["jobs"]["pose"]["id"] == j3["id"]
    assert c.post("/api/jobs/999/cancel").status_code == 404

    # worker_online follows the heartbeat file's age
    files.heartbeat.touch()
    assert c.get(url).json()["worker_online"] is True
    old = time.time() - services.WORKER_TIMEOUT_S - 1
    os.utime(files.heartbeat, (old, old))
    assert c.get(url).json()["worker_online"] is False
    files.heartbeat.unlink()


def check_run_all(c, vid):
    """TLD-0043: every step of several videos in one request, and what a step that ends without a result does to the rest."""
    with db.connect() as con:
        other = con.execute("INSERT INTO videos (filename, fps, duration_s, width, height) VALUES ('other.mp4', 10, 2, 64, 48)").lastrowid

    def run_all(*vids, court=False):
        r = c.post("/api/jobs", json={"video_ids": vids, "court": court})
        assert r.status_code == 201, r.text
        return r.json()

    def active():
        return [(j["video_id"], j["step"]) for j in c.get("/api/jobs").json()["jobs"]]

    # in the order the worker takes them; other.mp4 has no pose file, and its Body pose queued before is enough
    steps = ["court", "pose", "objects", "strokes"]
    assert run_all(vid, other, court=True) == {"queued": 8, "skipped": []}
    assert active() == [(v, s) for v in (vid, other) for s in steps]
    assert run_all(vid, other) == {"queued": 0, "skipped": [vid, other]}  # still active: never a second set behind the first

    # cancel all: the queued ones, not the running one
    running = c.get("/api/jobs").json()["jobs"][0]["id"]
    set_status(running, "running")
    assert c.post("/api/jobs/cancel").json() == {"cancelled": 7} and active() == [(vid, "court")]
    set_status(running, "done")

    # Body pose cancelled: what reads the pose file goes too, on that video only, and says why
    assert run_all(vid, other) == {"queued": 6, "skipped": []}
    pose = c.get(f"/api/videos/{other}/jobs").json()["jobs"]["pose"]["id"]
    assert c.post(f"/api/jobs/{pose}/cancel").status_code == 200
    jobs = c.get(f"/api/videos/{other}/jobs").json()["jobs"]
    assert [(jobs[s]["status"], jobs[s]["message"]) for s in ("objects", "strokes")] == [("cancelled", "Body pose was cancelled")] * 2
    assert active() == [(vid, s) for s in steps[1:]]
    # a late second Cancel of that job leaves the steps queued since alone
    run_all(other)
    assert c.post(f"/api/jobs/{pose}/cancel").status_code == 409 and len(active()) == 6
    c.post("/api/jobs/cancel")

    with db.connect() as con:  # 6 s of work on the 2 s clip
        con.execute("INSERT INTO jobs (video_id, step, status, started_at, finished_at) VALUES"
                    " (?, 'pose', 'done', '2026-01-01T00:00:00Z', '2026-01-01T00:00:06Z')", (other,))
    assert round(c.get("/api/jobs").json()["pace"]["pose"], 2) == 3
    assert c.post("/api/jobs", json={"video_ids": [vid, 999]}).status_code == 404 and active() == []  # all or nothing
    assert c.post("/api/jobs", json={"video_ids": []}).status_code == 422
    with db.connect() as con:
        con.execute("DELETE FROM videos WHERE id = ?", (other,))


def check_upload(c):
    def leftovers():
        return sorted(p.name for p in VIDEOS.glob(".upload-*"))

    src = DATA.parent / "source.mp4"  # outside data/, so the scan doesn't pick it up
    make_clip(src)
    clip = src.read_bytes()
    r = c.put("/api/videos/upload/uploaded.mp4", content=clip)
    assert r.status_code == 201, r.text
    v = r.json()
    assert v["filename"] == "uploaded.mp4" and v["exists"] and v["fps"] == 10 and v["duration_s"] == 2, v
    assert (VIDEOS / "uploaded.mp4").read_bytes() == clip and leftovers() == []
    assert "uploaded.mp4" in [x["filename"] for x in c.get("/api/videos").json()]

    r = c.put("/api/videos/upload/uploaded.mp4", content=clip)
    assert r.status_code == 409 and "already" in r.json()["detail"], r.text
    for bad in ("clip.avi", "clip", ".hidden.mp4", "..%2Fescape.mp4", "sub%2Fclip.mp4", "%2Ftmp%2Fclip.mp4",
                "a%00.mp4", "x" * 252 + ".mp4"):  # NUL and > 255 bytes were 500s
        r = c.put(f"/api/videos/upload/{bad}", content=clip)
        assert r.status_code == 422 and "plain file name" in r.json()["detail"], (bad, r.text)
    assert not (DATA.parent / "escape.mp4").exists() and not (VIDEOS / "sub").exists()

    # the file of a known row went missing ("Missing" on Home): uploading it again restores it, same row
    vid = v["id"]
    (VIDEOS / "uploaded.mp4").unlink()
    r = c.put("/api/videos/upload/uploaded.mp4", content=clip)
    assert r.status_code == 201 and r.json()["id"] == vid and r.json()["exists"], r.text

    r = c.put("/api/videos/upload/notes.mp4", content=b"not a video")  # right suffix, unreadable: removed again
    assert r.status_code == 422 and "can't read" in r.json()["detail"], r.text
    assert not (VIDEOS / "notes.mp4").exists()

    # over the limit -> 413 and nothing left behind, whether Content-Length says so or the stream does
    with settings(RICARDOVSKY_UPLOAD_MAX_MB="1"):
        mb = 1 << 20
        r = c.put("/api/videos/upload/big.mp4", content=b"x" * (mb + 1))
        assert r.status_code == 413 and r.json()["detail"] == "the upload limit is 1 MB", r.text
        r = c.put("/api/videos/upload/big.mp4", content=iter([b"x" * mb, b"x"]))  # chunked, no length
        assert r.status_code == 413, r.text
    assert not (VIDEOS / "big.mp4").exists() and leftovers() == []

    # [upload] extensions: anything else is refused on upload and skipped by the scan
    with settings(RICARDOVSKY_UPLOAD_EXTENSIONS='[".webm"]'):
        r = c.put("/api/videos/upload/clip2.mp4", content=clip)
        assert r.status_code == 422 and r.json()["detail"].endswith("ending in .webm"), r.text
        (VIDEOS / "fresh.mp4").write_bytes(clip)
        assert "fresh.mp4" not in [v["filename"] for v in c.get("/api/videos").json()]
    assert "fresh.mp4" in [v["filename"] for v in c.get("/api/videos").json()]
    (VIDEOS / "fresh.mp4").unlink()
    with db.connect() as con:
        con.execute("DELETE FROM videos WHERE filename = 'fresh.mp4'")


@contextmanager
def settings(**env):
    """Env overrides for the settings, read afresh (the app caches them once per process)."""
    os.environ.update(env)
    config.load.cache_clear()
    try:
        yield
    finally:
        for k in env:
            del os.environ[k]
        config.load.cache_clear()


def test_labels():
    """The Training data page's API (TLD-0026) on a 20-frame clip at 10 fps, 64x48."""
    make_clip(VIDEOS / "label-clip.mp4")
    with TestClient(app) as c:
        vid = next(v["id"] for v in c.get("/api/videos").json() if v["filename"] == "label-clip.mp4")
        assert c.get("/api/labelling/tasks").json()["racket"]["points"] == ["top", "bottom", "handle", "left", "right"]
        r = c.get(f"/api/videos/{vid}/frames/3.jpg")
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
        assert cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR).shape == (48, 64, 3)
        assert c.get(f"/api/videos/{vid}/frames/20.jpg").status_code == 422
        assert c.get("/api/videos/999/frames/0.jpg").status_code == 404

        # the guess: the objects file's racket at that frame, a low-confidence point unplaced
        rackets = [None] * 20
        rackets[3] = {"box": [30, 20, 10, 20], "kp": [[30, 12, 0.9], [30, 20, 0.9], [30, 29, 0.1], [26, 15, 0.8], [34, 15, 0.8]]}
        files.objects_path("label-clip.mp4").write_text(json.dumps({"version": 1, "racket": rackets}))
        g = c.get(f"/api/labelling/racket/{vid}/3").json()
        assert g["label"] is None and (g["width"], g["height"], g["fps"]) == (64, 48, 10)
        assert g["guess"] == [{"box": [25, 10, 35, 30], "points": [[30, 12, 2], [30, 20, 2], None, [26, 15, 2], [34, 15, 2]]}], g
        assert c.get(f"/api/labelling/racket/{vid}/4").json()["guess"] == []

        # a frame written whole: put, read, replace, skip
        obj = {"box": [10, 10, 30, 40], "points": [[20, 12, 2], [20, 25, 2], [20, 38, 1], None, None]}
        r = c.put(f"/api/labelling/racket/{vid}/5", json={"status": "done", "objects": [obj], "source": "guess"})
        assert r.status_code == 200 and r.json()["objects"] == [obj] and r.json()["source"] == "guess", r.text
        cut = {**obj, "points": [[20, -8, 0]] + obj["points"][1:]}  # the tip is above the picture: v 0
        r = c.put(f"/api/labelling/racket/{vid}/5", json={"status": "done", "objects": [cut, obj]})
        assert r.status_code == 200 and r.json()["objects"] == [cut, obj], r.text
        r = c.put(f"/api/labelling/racket/{vid}/5", json={"status": "done", "objects": [obj, obj]})
        assert len(r.json()["objects"]) == 2 and r.json()["source"] == "manual"
        assert c.get(f"/api/labelling/racket/{vid}/5").json()["label"]["objects"] == [obj, obj]
        r = c.put(f"/api/labelling/racket/{vid}/12", json={"status": "skipped", "objects": [obj]})
        assert r.json()["status"] == "skipped" and r.json()["objects"] == []  # skipped: never used, nothing kept
        timeline = f"/api/labelling/racket/{vid}/timeline"
        assert c.get(timeline).json() == {"5": "labelled", "12": "skipped"}
        bad_box = {**obj, "box": [10, 10, 70, 40]}
        for url, body, status in [
                (f"/api/labelling/racket/{vid}/6", {"status": "done", "objects": [bad_box]}, 422),  # outside the picture
                (f"/api/labelling/racket/{vid}/6", {"status": "done", "objects": [{**obj, "box": [30, 10, 10, 40]}]}, 422),
                (f"/api/labelling/racket/{vid}/6", {"status": "done", "objects": [{**obj, "points": obj["points"][:4]}]}, 422),
                (f"/api/labelling/racket/{vid}/6", {"status": "done", "objects": [{**obj, "points": [[20, 12, 3]] + obj["points"][1:]}]}, 422),
                *((f"/api/labelling/racket/{vid}/6", {"status": "done", "objects": [{**obj, "points": [p] + obj["points"][1:]}]}, 422)
                  for p in ([20, -8, 2], [20, 12, 0], [20, -49, 0])),  # outside but seen, inside but outside, too far
                (f"/api/labelling/ball/{vid}/6", {"status": "done"}, 422),  # unknown task
                (f"/api/labelling/racket/{vid}/20", {"status": "done"}, 422),  # past the end
                (f"/api/labelling/racket/{vid}/6", {"status": "maybe"}, 422),
                ("/api/labelling/racket/999/6", {"status": "done"}, 404)]:
            r = c.put(url, json=body)
            assert r.status_code == status, (url, body, r.text)

        # next: never a labelled or skipped frame, nor one within 1 s (10 frames) of a labelled one
        seen = {c.get(f"/api/labelling/racket/next?video={vid}").json()["frame"] for _ in range(40)}
        assert seen == {15, 16, 17, 18, 19}, seen
        assert c.get(f"/api/labelling/racket/next?video={vid}&pending_video={vid}&pending_frame=17").status_code == 404
        assert c.get(f"/api/labelling/racket/next?video={vid}&mode=strokes").status_code == 404  # no strokes
        assert c.get(f"/api/labelling/racket/next?video={vid}&mode=nope").status_code == 422
        assert c.get("/api/labelling/racket/next").status_code == 200  # any video
        assert c.get("/api/labelling/ball/next").status_code == 422
        [st] = c.get("/api/labelling/racket/stats").json()
        assert st == {"video_id": vid, "filename": "label-clip.mp4", "done": 1, "empty": 0, "skipped": 1, "objects": 2}, st

        ordered = f"/api/labelling/racket/next?mode=sequential&video={vid}"
        assert c.get("/api/labelling/racket/next?mode=sequential").status_code == 422
        assert c.get(f"{ordered}&pending_video={vid}&pending_frame=0").json()["frame"] == 1
        # After a timeline jump, continue from there, skipping reviewed frames and wrapping at the end.
        assert c.get(f"{ordered}&pending_video={vid}&pending_frame=4").json()["frame"] == 6
        assert c.get(f"{ordered}&pending_video={vid}&pending_frame=19").json()["frame"] == 0
        for n in range(20):
            if n in (5, 12):  # already saved or skipped
                continue
            frame = c.get(ordered).json()
            assert frame["previous"] == ([obj, obj] if n == 6 else [])
            assert (frame["video_id"], frame["frame"], frame["total_frames"]) == (vid, n, 20)
            assert c.put(f"/api/labelling/racket/{vid}/{n}", json={"status": "skipped"}).status_code == 200
        assert c.put(f"/api/labelling/racket/{vid}/13", json={"status": "done", "objects": []}).status_code == 200
        assert c.get(timeline).json()["13"] == "empty"
        assert c.get(ordered).status_code == 404

        # the file replaced by a shorter cut under the same name: a frame past its new end fails once, and the
        # video's length follows the file from then on, so no frame past it is offered again
        make_clip(VIDEOS / "label-clip.mp4", frames=8)
        assert c.get(f"/api/videos/{vid}/frames/15.jpg").status_code == 404
        v = next(v for v in c.get("/api/videos").json() if v["id"] == vid)
        assert round(v["duration_s"] * v["fps"]) == 8, v
        assert c.get(f"/api/videos/{vid}/frames/15.jpg").status_code == 422
        assert c.get(f"/api/labelling/racket/next?video={vid}").status_code == 404  # 0-7: all within 1 s of frame 5

    # a video's labels go with it
    con = db.connect()
    with con:
        con.execute("DELETE FROM videos WHERE id = ?", (vid,))
    assert con.execute("SELECT count(*) FROM labels WHERE video_id = ?", (vid,)).fetchone()[0] == 0
    con.close()
    files.objects_path("label-clip.mp4").unlink()
    (VIDEOS / "label-clip.mp4").unlink()


def test_migrate_from_v1():
    """A DB created before TLD-0007 (user_version 1) gains the jobs table and keeps its rows."""
    full, path = db.migrations, db.path
    db.path = Path(tempfile.mkdtemp()) / "v1.db"
    try:
        db.migrations = full[:1]
        db.migrate()
        with db.connect() as con:
            con.execute("INSERT INTO videos (filename, fps, duration_s, width, height) VALUES ('old.mp4', 25, 3, 64, 48)")
        db.migrations = full
        db.migrate()
        con = db.connect()
        assert con.execute("PRAGMA user_version").fetchone()[0] == len(full)
        with con:
            con.execute("INSERT INTO jobs (video_id, step) SELECT id, 'pose' FROM videos WHERE filename = 'old.mp4'")
        assert tuple(con.execute("SELECT status, progress FROM jobs").fetchone()) == ("queued", 0)
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        con.close()
    finally:
        db.migrations, db.path = full, path


def test_migrate_stroke_types():
    """Migration 3 (TLD-0010) rebuilds strokes: rows and ids kept, other -> unknown, the slices accepted."""
    full, path = db.migrations, db.path
    db.path = Path(tempfile.mkdtemp()) / "v2.db"
    try:
        db.migrations = full[:2]
        db.migrate()
        with db.connect() as con:
            vid = con.execute("INSERT INTO videos (filename, fps, duration_s, width, height)"
                              " VALUES ('old.mp4', 25, 9, 64, 48) RETURNING id").fetchone()[0]
            con.executemany("INSERT INTO strokes (id, video_id, type, start_s, end_s, contact_s) VALUES (?, ?, ?, 1, 2, 1.5)",
                            [(7, vid, "forehand"), (9, vid, "other")])
        db.migrations = full[:3]  # strokes still hang off videos at v3
        db.migrate()
        con = db.connect()
        assert con.execute("PRAGMA user_version").fetchone()[0] == 3
        assert [tuple(r) for r in con.execute("SELECT id, type, contact_s FROM strokes ORDER BY id")] == \
            [(7, "forehand", 1.5), (9, "unknown", 1.5)]
        with con:
            con.execute("INSERT INTO strokes (video_id, type, start_s, end_s) VALUES (?, 'backhand_slice', 3, 4)", (vid,))
        try:
            with con:
                con.execute("INSERT INTO strokes (video_id, type, start_s, end_s) VALUES (?, 'other', 3, 4)", (vid,))
            raise AssertionError("other still accepted")
        except sqlite3.IntegrityError as e:
            assert "unknown_stroke_type" in str(e)
        with con:
            con.execute("DELETE FROM videos")  # the cascade survived the rebuild
        assert con.execute("SELECT count(*) FROM strokes").fetchone()[0] == 0
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok" and not con.execute("PRAGMA foreign_key_check").fetchall()
        assert con.execute("SELECT name FROM sqlite_master WHERE name = 'strokes_video_start'").fetchone()
        con.close()
    finally:
        db.migrations, db.path = full, path


def test_migrate_stroke_sets():
    """Migration 4 (TLD-0012): every stroke moves, id and fields kept, into its video's Manual set, marked best; jobs kept."""
    full, path = db.migrations, db.path
    db.path = Path(tempfile.mkdtemp()) / "v3.db"
    try:
        db.migrations = full[:3]
        db.migrate()
        with db.connect() as con:
            a, b, empty = (con.execute("INSERT INTO videos (filename, fps, duration_s, width, height) VALUES (?, 25, 9, 64, 48)"
                                       " RETURNING id", (f,)).fetchone()[0] for f in ("a.mp4", "b.mp4", "empty.mp4"))
            con.executemany("INSERT INTO strokes (id, video_id, type, start_s, end_s, contact_s, notes) VALUES (?, ?, ?, ?, ?, ?, ?)",
                            [(3, a, "serve", 1, 2, 1.5, None), (5, a, "backhand_slice", 4, 5, None, "late"), (8, b, "unknown", 1, 2, 1.2, None)])
            con.execute("INSERT INTO jobs (video_id, step, status, message) VALUES (?, 'pose', 'done', 'ok')", (a,))
            before = [tuple(r) for r in con.execute("SELECT id, video_id, type, start_s, end_s, contact_s, notes, created_at"
                                                    " FROM strokes ORDER BY id")]
            jobs = [tuple(r) for r in con.execute("SELECT * FROM jobs")]
        db.migrations = full
        db.migrate()
        con = db.connect()
        assert con.execute("PRAGMA user_version").fetchone()[0] == len(full)
        assert [tuple(r) for r in con.execute("SELECT ss.video_id, name, source, params, is_best FROM stroke_sets ss ORDER BY video_id")] \
            == [(a, "Manual", "manual", None, 1), (b, "Manual", "manual", None, 1)]  # no set for a video without strokes
        after = [tuple(r) for r in con.execute("SELECT s.id, ss.video_id, type, start_s, end_s, contact_s, notes, s.created_at"
                                               " FROM strokes s JOIN stroke_sets ss ON ss.id = s.set_id ORDER BY s.id")]
        assert after == before and [tuple(r) for r in con.execute("SELECT * FROM jobs")] == jobs
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok" and not con.execute("PRAGMA foreign_key_check").fetchall()
        assert {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'index'")} >= \
            {"one_best_set", "strokes_set_start", "one_active_job"}

        for bad, msg in [  # the rules of a set, in the DB
            ((a, "Second", "manual", None, 1), "UNIQUE"),  # a second best for a
            ((a, "Manual", "manual", None, 0), "UNIQUE"),  # a second Manual for a
            ((a, "Auto", "auto", None, 0), "params_only_for_auto"),
            ((a, "Hand", "manual", "{}", 0), "params_only_for_auto"),
            ((a, " ", "manual", None, 0), "name_not_blank"),
        ]:
            try:
                with con:
                    con.execute("INSERT INTO stroke_sets (video_id, name, source, params, is_best) VALUES (?, ?, ?, ?, ?)", bad)
                raise AssertionError(f"accepted {bad}")
            except sqlite3.IntegrityError as e:
                assert msg in str(e), (bad, e)
        with con:
            con.execute("INSERT INTO jobs (video_id, step) VALUES (?, 'strokes')", (empty,))  # the new steps
            con.execute("INSERT INTO jobs (video_id, step) VALUES (?, 'court')", (empty,))
            con.execute("INSERT INTO jobs (video_id, step) VALUES (?, 'objects')", (empty,))
            con.execute("DELETE FROM videos WHERE id = ?", (a,))  # video -> sets -> strokes
        assert [r[0] for r in con.execute("SELECT id FROM strokes")] == [8]
        con.close()
    finally:
        db.migrations, db.path = full, path


def test_net_from_camera():
    """#24: a court seen by a known broadcast-like camera gives back that camera's net, posts up the image."""
    from ricardovsky.domain import court
    from ricardovsky.domain.geometry import Court, Net
    w, h, f = 1280, 720, 1500.0
    centre = np.array([0.5, -30.0, 9.0])  # metres: behind the near baseline, 9 m up
    z = np.array([0, 2.0, 0]) - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    rot = np.stack([x, np.cross(z, x), z])
    p = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]) @ np.column_stack([rot, -rot @ centre])

    def proj(pt):
        q = p @ [*pt, 1]
        return q[:2] / q[2]
    got = Net.drawing(Court([proj((mx, my, 0)).tolist() for mx, my in court.METRES]), w, h)
    px = court.NET_END_X
    sag = lambda sx: court.NET_CENTRE_H + (court.NET_POST_H - court.NET_CENTRE_H) * (sx / px) ** 2
    assert np.abs(np.array(got["tape"]) - [proj((sx, 0, sag(sx))) for sx in np.linspace(-px, px, 9)]).max() < 0.1
    assert np.abs(np.array(got["ground"]) - [proj((-px, 0, 0)), proj((px, 0, 0))]).max() < 0.1
    (bottom, top), _ = got["posts"]
    assert top[1] < bottom[1] - 20  # the post stands up the image


if __name__ == "__main__":
    test_api()  # first: it checks that startup creates the missing data dir
    test_labels()
    test_net_from_camera()
    test_migrate_from_v1()
    test_migrate_stroke_types()
    test_migrate_stroke_sets()
    print("ok")
