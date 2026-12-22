"""/api/review (TLD-0039): where the held-out check (make check-strokes) and the labels disagree, one card each, and the
owner's answers, which correct the labels. Matching is the evaluation's, so the cards add up to the reported scores."""
from collections import Counter
from typing import Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel, ConfigDict

from ricardovsky.app import App
from ricardovsky.domain.errors import Conflict, Invalid, NotFound
from ricardovsky.engines.strokes.evaluate import StrokeEvaluator
from ricardovsky.storage import splits

router = APIRouter()
VALUE = ("type", "start_s", "contact_s", "end_s")
SAME = 0.5  # an extra detection covering this share of an answered one (the shorter of the two) is the same moment


class Value(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    type: str
    start_s: float
    contact_s: float | None = None
    end_s: float


class Label(Value):
    id: int


class Answer(BaseModel):
    video_id: int
    kind: Literal["extra", "missed", "type", "timing"]
    detected: Value | None = None
    label: Label | None = None  # as the card showed it: a label changed since is a conflict
    value: Value | None = None  # the label from now on; null: not a stroke


def value(row):
    return row and {k: row[k] for k in VALUE}


def overlap(a, b):
    return min(a["end_s"], b["end_s"]) - max(a["start_s"], b["start_s"])


def same_moment(a, b):
    return overlap(a, b) >= SAME * min(a["end_s"] - a["start_s"], b["end_s"] - b["start_s"])


def disagreements(fps, labels, detected):
    """[(kind, detected or None, label or None)]: unmatched ones that overlap are one stroke timed differently."""
    score = StrokeEvaluator([{"name": "", "fps": fps, "labels": labels, "pred": detected}])
    pairs = [(p["id"], lab["id"], p["type"] == lab["type"]) for _, p, lab in score.pairs + score.live_pairs]
    by_id = {x["id"]: x for x in labels}, {x["id"]: x for x in detected}
    out = [("type", by_id[1][p], by_id[0][lab]) for p, lab, same in pairs if not same]
    missed = [x for x in labels if x["id"] not in {lab for _, lab, _ in pairs}]
    for d in detected:
        if d["id"] in {p for p, _, _ in pairs}:
            continue
        near = max(missed, key=lambda x: overlap(x, d), default=None)
        if near and overlap(near, d) > 0:
            missed.remove(near)
            out.append(("timing", d, near))
        else:
            out.append(("extra", d, None))
    return out + [("missed", None, x) for x in missed]


def answered(kind, detected, label, answers):
    """A label the owner already confirmed, or an extra detection at a moment they already judged."""
    if kind == "extra":
        return any(a["kind"] == "extra" and same_moment(a, detected) for a in answers)
    return any(value(a["after"]) == value(label) for a in answers)


def visible(session):
    """The library without the frozen final test, or Invalid when the split cannot be verified."""
    try:
        plan = splits.load(App.get().data)
        if plan:
            splits.check_library(plan["recordings"], session.videos.recordings())
    except (ValueError, TypeError, KeyError) as e:
        raise Invalid(f"Check the recording split. {e}") from e
    return [v for v in session.reviews.videos()
            if not plan or plan["recordings"].get(v["filename"], {}).get("split") in ("train", "validation")]


@router.get("/api/review")
def queue():
    """{checked: when, cards, answered: {kind: {kept, removed}}}; checked null: make check-strokes has not run."""
    with App.get().db.session() as s:
        videos, cards, tally = visible(s), [], {}
        for v in videos:
            answers = s.reviews.answers(v["id"])
            for a in answers:
                tally.setdefault(a["kind"], Counter())["kept" if a["after"] else "removed"] += 1
            for kind, d, lab in disagreements(v["fps"], s.reviews.strokes(v["truth"]), s.reviews.strokes(v["checked"])):
                if not answered(kind, d, lab, answers):
                    cards.append({"kind": kind, "video_id": v["id"], "filename": v["filename"], "detected": d, "label": lab})
    return {"checked": max((v["checked_at"] for v in videos), default=None), "cards": cards, "answered": tally}


@router.post("/api/review/answers", status_code=201)
def answer(body: Answer):
    """The label corrected and the answer stored, in one transaction. {id}, to undo it."""
    label, new = body.label, body.value and body.value.model_dump()
    if (body.kind == "extra") != (label is None) or (body.kind != "missed" and body.detected is None):
        raise Invalid(f"a card of kind {body.kind} needs its " + ("detection alone" if body.kind == "extra" else "label"))
    with App.get().db.session() as s:
        video = next((v for v in visible(s) if v["id"] == body.video_id), None)
        if video is None:
            raise NotFound(f"video {body.video_id} has nothing to review")
        moment = (label or body.detected).model_dump()
        if label:
            before = s.reviews.row(label.id)
            if before is None or before["set_id"] != video["truth"] or value(before) != value(moment):
                raise Conflict("this label changed since the card was shown")
            sid = label.id
            if new is None:
                s.strokes.delete(sid)
            elif new != value(before):
                s.strokes.update(sid, new)
        else:
            if answered("extra", moment, None, s.reviews.answers(video["id"])):
                raise Conflict("this moment is already answered")
            before, sid = None, new and s.strokes.add(video["truth"], new)
        after = s.reviews.row(sid) if new else None
        return {"id": s.reviews.add(video["id"], body.kind, moment, before, after)}


@router.delete("/api/review/answers/{rid}", status_code=204)
def undo(rid: int):
    """The label exactly as it was before the answer; a conflict if it was edited since."""
    with App.get().db.session() as s:
        r = s.reviews.get(rid)
        before, after = r["before"], r["after"]
        if s.reviews.row((after or before or {"id": None})["id"]) != after:
            raise Conflict("this label changed since the answer: correct it on the Strokes page")
        if after and not before:
            s.strokes.delete(after["id"])
        elif before and not after:
            s.reviews.restore(before)
        elif before != after:
            s.strokes.update(before["id"], value(before))
        s.reviews.delete(rid)
    return Response(status_code=204)
