"""/api/videos/{id}/court, /api/court-shots/{id}[/reset] (TLD-0014): the court found in each camera shot, and the
owner's corrections. Every edit re-fits a homography from the court model, so what is stored is always a whole court."""
from typing import Annotated

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from ricardovsky.app import App
from ricardovsky.domain import court
from ricardovsky.domain.errors import Invalid
from ricardovsky.domain.geometry import Court, Net

N = len(court.POINTS)
router = APIRouter()


class ShotEdit(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    keypoints: Annotated[list[tuple[float, float]], Field(min_length=N, max_length=N)] | None  # null: no court in this shot
    pinned: list[int] = []  # indices of the keypoints the owner placed; the rest are re-fitted around them


def as_shot(shot):
    """A stored shot as the page gets it: with the net drawn through its court, without the video's size."""
    width, height = shot.pop("width"), shot.pop("height")
    return {**shot, "net": Net.drawing(shot["keypoints"] and Court(shot["keypoints"]), width, height)}


def session():
    return App.get().db.session()


@router.get("/api/videos/{vid}/court")
def video_court(vid: int):
    """The court model (point names, lines) and the video's shots in frame order; no shots until the court step ran."""
    with session() as s:
        s.videos.get(vid)
        shots = [as_shot(shot) for shot in s.court.shots(vid)]
    return {"points": [name for name, _, _ in court.POINTS], "lines": court.LINES, "shots": shots}


@router.put("/api/court-shots/{sid}")
def edit_shot(sid: int, body: ShotEdit):
    if any(not 0 <= i < N for i in body.pinned):
        raise Invalid(f"pinned: keypoint indices are 0 to {N - 1}")
    pinned = sorted(set(body.pinned))
    keypoints = None if body.keypoints is None else Court.through(body.keypoints, pinned).keypoints
    with session() as s:
        s.court.get(sid)
        s.court.edit(sid, keypoints, pinned if keypoints else [])
        return as_shot(s.court.get(sid))


@router.post("/api/court-shots/{sid}/reset")
def reset_shot(sid: int):
    """Back to the court step's fit; where it found none, a default court to drag into place (an edit, then)."""
    with session() as s:
        shot = s.court.get(sid)
        if shot["auto"] is None:
            s.court.edit(sid, Court.default(shot["width"], shot["height"]).keypoints, [])
        else:
            s.court.reset(sid)
        return as_shot(s.court.get(sid))
