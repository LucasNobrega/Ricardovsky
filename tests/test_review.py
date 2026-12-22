"""The stroke review queue (TLD-0039) on a temporary data dir: python -m tests.test_review"""
import json
import os
import tempfile
from pathlib import Path

DATA = Path(tempfile.mkdtemp()) / "data"
os.environ["RICARDOVSKY_PATHS_DATA"] = str(DATA)
os.environ["RICARDOVSKY_CONFIG"] = str(DATA.parent / "none.toml")  # defaults, never the checkout's file

from fastapi.testclient import TestClient

from ricardovsky.api.main import app
from ricardovsky.app import App
from ricardovsky.domain.splits import partition
from ricardovsky.storage.experiments import fingerprint

URL = "/api/review/answers"


def stroke(kind, start, contact, end, score=None):
    return {"type": kind, "start_s": start, "contact_s": contact, "end_s": end, "score": score}


LABELS = [stroke("serve", 1, 1.5, 2), stroke("forehand", 11, 11.5, 12), stroke("backhand", 21, 21.5, 22), stroke("serve", 31, 31.5, 32)]
FOUND = [stroke("serve", 1, 1.52, 2, .9),  # agrees
         stroke("backhand", 11, 11.5, 12, .8),  # another type
         stroke("backhand", 21.5, 21.9, 22.5, .7),  # the same stroke, timed differently
         stroke("forehand", 41, 41.5, 42, .6)]  # extra; the label at 31 s is missed


def check(s, vid, name, found=FOUND):
    s.strokes.add_auto_set(vid, name, {"spotter": "learned", "check": True}, found)


def library(name):
    with App.get().db.session() as s:
        vid = s.videos.add(name, (30, 60, 64, 48))
        truth = s.strokes.add_manual_set(vid, "Manual")
        for x in LABELS:
            s.strokes.add(truth, x)
        s.strokes.add_auto_set(vid, "Auto", {"spotter": "rules"}, [])  # an ordinary run is not a check
        check(s, vid, "Check 1")
    return vid, truth


def rows(truth):
    with App.get().db.session() as s:
        return [dict(r) for r in s.strokes.con.execute("SELECT * FROM strokes WHERE set_id = ? ORDER BY id", (truth,))]


def body(card, value):
    return {**{k: card[k] for k in ("video_id", "kind", "detected", "label")}, "value": value}


def test_answers(c, vid, truth):
    """Every card both ways: the labels change as asked, the card goes, and undo puts the exact rows back."""
    start = rows(truth)
    cards = {x["kind"]: x for x in c.get("/api/review").json()["cards"]}
    assert len(cards) == 4 and {k: (x["label"] or x["detected"])["start_s"] for k, x in cards.items()} == {
        "type": 11, "timing": 21, "missed": 31, "extra": 41}, cards
    extra, missed = cards["extra"]["detected"], cards["missed"]["label"]
    typed, timed = cards["type"], cards["timing"]
    for kind, new, want in [
            ("extra", extra, ("forehand", 41, 5)), ("extra", None, (None, None, 4)),
            ("missed", missed, ("serve", 31, 4)), ("missed", None, (None, None, 3)),
            ("type", {**typed["label"], "type": "backhand"}, ("backhand", 11, 4)), ("type", typed["label"], ("forehand", 11, 4)),
            ("timing", {**timed["detected"], "type": "backhand"}, ("backhand", 21.5, 4)), ("timing", timed["label"], ("backhand", 21, 4))]:
        r = c.post(URL, json=body(cards[kind], new))
        assert r.status_code == 201, r.text
        after = rows(truth)
        assert len(after) == want[2], (kind, new)
        if want[0]:
            assert any((x["type"], x["start_s"]) == want[:2] for x in after), (kind, after)
        left = c.get("/api/review").json()
        assert kind not in {x["kind"] for x in left["cards"]} and len(left["cards"]) == 3, (kind, left)
        assert left["answered"] == {kind: {"kept" if new else "removed": 1}}
        assert c.delete(f"{URL}/{r.json()['id']}").status_code == 204
        assert rows(truth) == start, kind
    return cards


def test_refused(c, vid, truth, cards):
    start = rows(truth)
    missed, extra = cards["missed"], cards["extra"]
    stale = {**missed, "label": {**missed["label"], "type": "forehand"}}
    for payload, status in [(body(stale, None), 409), (body({**missed, "video_id": 999}, None), 404),
                            (body({**extra, "label": missed["label"]}, None), 422), (body({**missed, "label": None}, None), 422),
                            (body(extra, {**extra["detected"], "end_s": 1}), 422), (body(extra, {**extra["detected"], "type": "lob"}), 422),
                            (body({**missed, "kind": "other"}, None), 422)]:
        r = c.post(URL, json=payload)
        assert r.status_code == status, (payload, r.text)
    assert rows(truth) == start and c.get("/api/review").json()["answered"] == {}
    # a label edited since the answer is not overwritten by undo
    r = c.post(URL, json=body(extra, extra["detected"])).json()
    new = rows(truth)[-1]
    c.patch(f"/api/strokes/{new['id']}", json={"type": "serve"})
    assert c.delete(f"{URL}/{r['id']}").status_code == 409
    c.patch(f"/api/strokes/{new['id']}", json={"type": "forehand"})
    assert c.delete(f"{URL}/{r['id']}").status_code == 204 and rows(truth) == start


def test_not_asked_again(c, vid, cards):
    for kind, value in [("extra", None), ("missed", cards["missed"]["label"]), ("type", cards["type"]["label"]),
                        ("timing", cards["timing"]["label"])]:
        assert c.post(URL, json=body(cards[kind], value)).status_code == 201
    assert c.post(URL, json=body(cards["extra"], None)).status_code == 409  # a second tab
    with App.get().db.session() as s:  # a later check, its strokes a little elsewhere, and one new
        check(s, vid, "Check 2", [{**x, "end_s": x["end_s"] + .1} for x in FOUND] + [stroke("serve", 51, 51.5, 52, .9)])
    [card] = c.get("/api/review").json()["cards"]
    assert card["kind"] == "extra" and card["detected"]["start_s"] == 51


def test_final_test_hidden(c):
    """With a frozen split, its final test never enters the queue, nor can it be answered."""
    with App.get().db.session() as s:
        recordings = s.videos.recordings()
    split = partition({n: {**v, "players": [n], "session": n, "source": n, "reviewed": [[0, 60]], "split": None}
                       for n, v in recordings.items()}, 0)
    doc = {"schema": 1, "seed": 0, "recordings": split}
    (DATA / "splits").mkdir()
    (DATA / "splits" / "frozen.json").write_text(json.dumps({**doc, "hash": fingerprint(doc)}))
    hidden = {n for n, r in split.items() if r["split"] == "test"}
    shown = {x["filename"] for x in c.get("/api/review").json()["cards"]}
    assert hidden and shown and not hidden & shown, (hidden, shown)
    with App.get().db.session() as s:
        vid = s.videos.by_filename(hidden.pop())[0]
    assert c.post(URL, json={"video_id": vid, "kind": "extra", "detected": FOUND[3], "value": None}).status_code == 404


if __name__ == "__main__":
    with TestClient(app) as client:
        assert client.get("/api/review").json() == {"checked": None, "cards": [], "answered": {}}
        video, manual = library("a.mp4")
        asked = test_answers(client, video, manual)
        test_refused(client, video, manual, asked)
        test_not_asked_again(client, video, asked)
        for other in "bcdef":
            library(f"{other}.mp4")
        test_final_test_hidden(client)
    print("test_review: ok")
