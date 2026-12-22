"""Our racket labels into a training set (TLD-0027): the export, the split by video, the promotion. Synthetic clips and a
temporary DB, no GPU: python -m tests.test_racket_dataset"""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ricardovsky.engines.racket.train import RacketExport, better, both_yaml, promote
from ricardovsky.storage.database import Database

TMP = Path(tempfile.mkdtemp())


def make_clip(path, frames=20, size=(64, 48)):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for i in range(frames):
        out.write(np.full((size[1], size[0], 3), i * 10, np.uint8))
    out.release()


RACKET = {"box": [8, 8, 24, 40], "points": [[16, 10, 2], [16, 20, 2], [16, 38, 1], None, None]}


def labelled(db, rows):
    """rows: [(filename, frame, status, objects)] put into the labels table."""
    with db.session() as s:
        for name, frame, status, objects in rows:
            s.labels.put("racket", s.videos.add(name, (10, 2, 64, 48)), frame, status, objects, "manual")
        return s.labels.done("racket")


def test_export():
    db = Database(TMP / "db.sqlite")
    db.migrate()
    for name in ("a.mp4", "b.mp4"):
        make_clip(TMP / name)
    rows = labelled(db, [("a.mp4", 3, "done", [RACKET]), ("a.mp4", 15, "done", []), ("a.mp4", 9, "skipped", []),
                         ("b.mp4", 5, "done", [RACKET, RACKET])])
    ex, out = RacketExport(lambda f: TMP / f, test=["b.mp4"]), TMP / "racket-own"
    m = ex.write(rows, out)
    sa = ex.split("a.mp4")
    assert sa in ("train", "val") and m["videos"]["b.mp4"]["split"] == "test", m
    # the normalised numbers: box (16, 24) 16 x 32 on 64 x 48; a null point 0 0 0; the hidden one keeps v 1
    want = "0 0.250000 0.500000 0.250000 0.666667 0.250000 0.208333 2 0.250000 0.416667 2 0.250000 0.791667 1 0 0 0 0 0 0\n"
    assert (out / "labels" / sa / "a_000003.txt").read_text() == want
    assert (out / "labels" / sa / "a_000015.txt").read_text() == ""  # nothing in it: a negative
    assert not list(out.glob("*/*/a_000009.*"))  # skipped: never written
    assert (out / "labels" / "test" / "b_000005.txt").read_text() == want * 2
    img = cv2.imread(str(out / "images" / sa / "a_000003.jpg"))
    assert img.shape == (48, 64, 3) and abs(int(img.mean()) - 30) <= 3, img.mean()  # frame 3: grey 30, the page's decode
    assert m["frames"] == {sa: 2, "test": 1, ({"train", "val"} - {sa}).pop(): 0} and m["objects"]["test"] == 2, m
    assert json.loads((out / "manifest.json").read_text()) == m
    assert "kpt_shape: [5, 3]" in (out / "data.yaml").read_text()
    # every frame of a video in one split, and the split unchanged as labels grow; a rewrite drops nothing stale
    more = labelled(db, [("a.mp4", 18, "done", [RACKET])])
    m2 = ex.write(more, out)
    assert m2["videos"]["a.mp4"]["split"] == sa and m2["frames"][sa] == 3 and m2["hash"] != m["hash"]
    assert {p.parent.name for p in out.glob("labels/*/a_*.txt")} == {sa}
    # without named test videos, a stable hash picks ~20 % for test
    splits = [RacketExport(None).split(f"v{i}.mp4") for i in range(1000)]
    assert 150 < splits.count("test") < 250 and 50 < splits.count("val") < 120, (splits.count("test"), splits.count("val"))
    assert splits == [RacketExport(None).split(f"v{i}.mp4") for i in range(1000)]
    # training on both sets: their train and val dirs
    y = both_yaml([out, TMP / "nothing"], TMP / "both.yaml").read_text()
    assert f'"{(out / "images" / sa).resolve()}"' in y and "nothing" not in y, y


def test_outside():
    """A point the edge cuts off trains nothing: ultralytics rejects coordinates outside the image."""
    cut = {"box": [8, 0, 24, 40], "points": [[16, -9, 0], [16, 10, 2], [16, 38, 1], None, None]}
    assert RacketExport.label(cut, 64, 48).split()[5:] == ["0", "0", "0", "0.250000", "0.208333", "2",
                                                          "0.250000", "0.791667", "1", "0", "0", "0", "0", "0", "0"]


def test_promote():
    new = {"racketvision": {"pck": 0.70, "rackets": 900}, "own": {"pck": 0.60, "rackets": 150}}
    cur = {"racketvision": {"pck": 0.75, "rackets": 900}, "own": {"pck": 0.40, "rackets": 150}}
    assert better(new, cur, 100)[0]  # ours decides: 0.60 > 0.40
    assert not better(new, cur, 200)[0]  # too few of ours: RacketVision's decides, 0.70 < 0.75
    assert not better({"racketvision": {"pck": 0.70, "rackets": 900}}, cur, 100)[0]
    assert better(new, None, 100) == (True, "no current model")
    models = TMP / "models"
    models.mkdir()
    (models / "r.pt").write_text("old")
    (models / "r.json").write_text("{}")
    (TMP / "best.pt").write_text("new")
    promote(models, "r.pt", TMP / "best.pt", {"metrics": new})
    assert (models / "r.pt").read_text() == "new" and (models / "r.prev.pt").read_text() == "old"
    assert (models / "r.prev.json").read_text() == "{}" and json.loads((models / "r.json").read_text()) == {"metrics": new}


if __name__ == "__main__":
    test_export()
    test_outside()
    test_promote()
    print("test_racket_dataset: ok")
