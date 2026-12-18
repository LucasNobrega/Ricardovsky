"""API self-check for TLD-0002 on a temporary data dir: python test_api.py"""
import os
import sqlite3
import tempfile
from pathlib import Path

import cv2
import numpy as np

DATA = Path(tempfile.mkdtemp()) / "data"  # missing on purpose: startup must create it
os.environ["RICARDOVSKY_DATA"] = str(DATA)

from fastapi.testclient import TestClient

from app import db
from app.main import app


def make_clip(path, fps=10, frames=20, size=(64, 48)):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        out.write(np.full((size[1], size[0], 3), i * 10, np.uint8))
    out.release()


def test_api():
    with TestClient(app) as c:
        # empty data dir: schema created, version 1, no videos
        assert DATA.is_dir()
        assert db.connect().execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS) == 1
        assert c.get("/api/videos").json() == []

        # the two pages (TLD-0005)
        for page, marker in [("/", 'src="/static/home.js"'), ("/label", 'src="/static/label.js"')]:
            r = c.get(page)
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/html") and marker in r.text, page

        # dropping a video in makes it appear with its metadata
        make_clip(DATA / "test-clip.mp4")
        (DATA / "notes.txt").write_text("not a video")
        [v] = c.get("/api/videos").json()
        assert v["filename"] == "test-clip.mp4" and v["exists"] and v["stroke_count"] == 0
        assert v["fps"] == 10 and v["duration_s"] == 2 and (v["width"], v["height"]) == (64, 48)
        assert v["player"] is None and v["hand"] is None
        vid = v["id"]

        # metadata: player created by name, hand on the player, ISO date checked
        r = c.patch(f"/api/videos/{vid}", json={"player": "Test Player", "hand": "right", "played_on": "2013-03-17"})
        assert r.status_code == 200, r.text
        assert (r.json()["player"], r.json()["hand"], r.json()["played_on"]) == ("Test Player", "right", "2013-03-17")
        r = c.patch(f"/api/videos/{vid}", json={"tournament": "Test Open"})
        assert r.json()["tournament"] == "Test Open" and r.json()["player"] == "Test Player"  # partial update
        for bad in ({"played_on": "17/03/2013"}, {"hand": "both"}):
            r = c.patch(f"/api/videos/{vid}", json=bad)
            assert r.status_code == 422 and isinstance(r.json()["detail"], str), r.text
        assert c.patch("/api/videos/999", json={}).status_code == 404

        # strokes: create, list in time order, partial update, delete
        r = c.post(f"/api/videos/{vid}/strokes", json={"type": "forehand", "start_s": 1.0, "end_s": 1.8, "contact_s": 1.4})
        assert r.status_code == 201, r.text
        s1 = r.json()
        assert s1 == {"id": s1["id"], "type": "forehand", "start_s": 1.0, "end_s": 1.8, "contact_s": 1.4, "notes": None}
        s0 = c.post(f"/api/videos/{vid}/strokes", json={"type": "serve", "start_s": 0, "end_s": 0.9}).json()
        assert [s["id"] for s in c.get(f"/api/videos/{vid}/strokes").json()] == [s0["id"], s1["id"]]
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
            r = c.post(f"/api/videos/{vid}/strokes", json=bad)
            assert r.status_code == 422 and msg in r.json()["detail"], r.text
        inf = '{"type": "serve", "start_s": 0, "end_s": Infinity}'
        r = c.post(f"/api/videos/{vid}/strokes", content=inf, headers={"content-type": "application/json"})
        assert r.status_code == 422, r.text  # json.loads accepts Infinity; it must not reach the DB
        r = c.patch(f"/api/strokes/{s1['id']}", json={"end_s": 0.5})
        assert r.status_code == 422 and "end_after_start" in r.json()["detail"], r.text
        assert c.post("/api/videos/999/strokes", json={"type": "serve", "start_s": 0, "end_s": 1}).status_code == 404

        assert c.delete(f"/api/strokes/{s0['id']}").status_code == 204
        assert c.delete(f"/api/strokes/{s0['id']}").status_code == 404

        # file: full, and Range -> 206 so the browser can seek
        size = (DATA / "test-clip.mp4").stat().st_size
        r = c.get(f"/api/videos/{vid}/file")
        assert r.status_code == 200 and len(r.content) == size
        r = c.get(f"/api/videos/{vid}/file", headers={"Range": "bytes=0-9"})
        assert r.status_code == 206 and len(r.content) == 10 and r.headers["content-range"] == f"bytes 0-9/{size}"

        # pose (TLD-0006): 404 with the make hint until track.py has written poses/<filename>.json
        r = c.get(f"/api/videos/{vid}/pose")
        assert r.status_code == 404 and r.json()["detail"] == "no pose yet: make pose VIDEO=data/test-clip.mp4", r.text
        (DATA / "poses").mkdir()
        pose = '{"version": 1, "video": "test-clip.mp4", "fps": 10, "frames": 20, "smooth": [[[1.5, 2], null]]}'
        (DATA / "poses" / "test-clip.mp4.json").write_text(pose)
        r = c.get(f"/api/videos/{vid}/pose")
        assert r.status_code == 200 and r.headers["content-type"] == "application/json" and r.text == pose, r.text
        assert c.get("/api/videos/999/pose").status_code == 404
        # a filename that climbs out of poses/ is refused even when the target exists
        (DATA / "secret.mp4.json").write_text("{}")
        with db.connect() as con:
            bad = con.execute("INSERT INTO videos (filename, fps, duration_s, width, height) VALUES ('../secret.mp4', 10, 2, 64, 48)").lastrowid
        r = c.get(f"/api/videos/{bad}/pose")
        assert r.status_code == 404 and "no pose yet" in r.json()["detail"], r.text
        with db.connect() as con:
            con.execute("DELETE FROM videos WHERE id = ?", (bad,))

        # file gone from disk: row and labels stay, exists=false
        (DATA / "test-clip.mp4").rename(DATA / "moved.bin")
        v = c.get("/api/videos").json()[0]
        assert not v["exists"] and v["stroke_count"] == 1
        assert c.get(f"/api/videos/{vid}/file").status_code == 404

    # restart: migration is a no-op, data kept
    db.migrate()
    con = db.connect()
    assert con.execute("PRAGMA user_version").fetchone()[0] == 1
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
    assert con.execute("SELECT count(*) FROM strokes").fetchone()[0] == 0
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []
    assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


if __name__ == "__main__":
    test_api()
    print("ok")
