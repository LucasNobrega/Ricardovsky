"""/api/videos/{id}/stroke-sets, /api/stroke-sets/{id}[/strokes], /api/strokes/{id}: a video's stroke sets, each a
whole set of strokes, by hand or from an automatic run, and the strokes in them (TLD-0002, 0004, 0012);
/api/stroke-sets/{id}/motion (TLD-0029): each stroke as movement of the body chain."""
from fastapi import APIRouter, Response
from pydantic import BaseModel, ConfigDict

from ricardovsky.app import App
from ricardovsky.storage.coverage import review

router = APIRouter()


class StrokePatch(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)  # inf would be stored, then break every JSON response

    type: str | None = None
    start_s: float | None = None
    end_s: float | None = None
    contact_s: float | None = None
    notes: str | None = None


class Stroke(StrokePatch):
    type: str
    start_s: float
    end_s: float


class SetCreate(BaseModel):
    name: str
    copy_from: int | None = None  # a set of the same video whose strokes are copied in


class SetPatch(BaseModel):
    name: str | None = None
    is_best: bool | None = None


def strokes():
    return App.get().api.strokes


@router.get("/api/videos/{vid}/stroke-sets")
def list_sets(vid: int):
    return strokes().sets(vid)


@router.post("/api/videos/{vid}/stroke-sets", status_code=201)
def create_set(vid: int, body: SetCreate):
    return strokes().create_set(vid, body.name, body.copy_from)


@router.patch("/api/stroke-sets/{set_id}")
def patch_set(set_id: int, body: SetPatch):
    return strokes().update_set(set_id, body.model_dump(exclude_unset=True, exclude_none=True))  # SetPatch's fields only


@router.delete("/api/stroke-sets/{set_id}", status_code=204)
def delete_set(set_id: int):
    strokes().delete_set(set_id)
    return Response(status_code=204)


@router.get("/api/stroke-sets/{set_id}/strokes")
def list_strokes(set_id: int):
    return strokes().strokes(set_id)


@router.get("/api/stroke-sets/{set_id}/motion")
def stroke_set_motion(set_id: int):
    return strokes().motion(set_id)


@router.post("/api/stroke-sets/{set_id}/strokes", status_code=201)
def create_stroke(set_id: int, body: Stroke):
    return strokes().add_stroke(set_id, body.model_dump())


@router.patch("/api/strokes/{sid}")
def patch_stroke(sid: int, body: StrokePatch):
    return strokes().update_stroke(sid, body.model_dump(exclude_unset=True))  # StrokePatch's fields only


@router.delete("/api/strokes/{sid}", status_code=204)
def delete_stroke(sid: int):
    strokes().delete_stroke(sid)
    return Response(status_code=204)


class Coverage(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, extra="forbid")
    version: str
    reviewed: list[list[float]]


@router.get("/api/videos/{vid}/reviewed")
def reviewed(vid: int):
    return review(App.get(), vid)


@router.put("/api/videos/{vid}/reviewed")
def save_reviewed(vid: int, body: Coverage):
    return review(App.get(), vid, body)
