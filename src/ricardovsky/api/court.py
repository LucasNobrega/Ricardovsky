"""/api/videos/{id}/court, /api/court-shots/{id}[/reset] (TLD-0014): the court in each camera shot, the owner's edits;
/api/videos/{id}/framing (#50): the camera check, the court fitted on a few frames and what to change;
/api/videos/{id}/framing (#50): the camera check, the court on a few frames;
/api/videos/{id}/court-track (TLD-0017, 0018): the player's feet on it, in metres, and how they moved;
/api/stroke-sets/{id}/movement (TLD-0018): the player's movement per stroke."""
from typing import Annotated

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from ricardovsky.app import App
from ricardovsky.domain import court as model

N = len(model.POINTS)
router = APIRouter()


class ShotEdit(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    keypoints: Annotated[list[tuple[float, float]], Field(min_length=N, max_length=N)] | None  # null: no court in this shot
    pinned: list[int] = []  # indices of the keypoints the owner placed; the rest are re-fitted around them


def court():
    return App.get().api.court


@router.get("/api/videos/{vid}/court")
def video_court(vid: int):
    return court().court(vid)


@router.get("/api/videos/{vid}/framing")
def video_framing(vid: int):
    return court().framing(vid)


@router.get("/api/videos/{vid}/court-track")
def video_court_track(vid: int):
    return court().track(vid)


@router.get("/api/stroke-sets/{set_id}/movement")
def stroke_set_movement(set_id: int):
    return court().movement(set_id)


@router.put("/api/court-shots/{sid}")
def edit_shot(sid: int, body: ShotEdit):
    return court().edit(sid, body.keypoints, body.pinned)


@router.post("/api/court-shots/{sid}/reset")
def reset_shot(sid: int):
    return court().reset(sid)
