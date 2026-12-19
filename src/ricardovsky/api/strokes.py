"""/api/videos/{id}/stroke-sets, /api/stroke-sets/{id}[/strokes], /api/strokes/{id}: a video's stroke sets, each a
whole set of strokes, by hand or from an automatic run, and the strokes in them (TLD-0002, 0004, 0012)."""
from fastapi import APIRouter, Response
from pydantic import BaseModel, ConfigDict

from ricardovsky.app import App
from ricardovsky.domain.errors import Invalid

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


def session():
    return App.get().db.session()


@router.get("/api/videos/{vid}/stroke-sets")
def list_sets(vid: int):
    with session() as s:
        s.videos.get(vid)
        return s.strokes.sets(vid)


@router.post("/api/videos/{vid}/stroke-sets", status_code=201)
def create_set(vid: int, body: SetCreate):
    with session() as s:
        s.videos.get(vid)
        if body.copy_from is not None and s.strokes.get_set(body.copy_from)["video_id"] != vid:
            raise Invalid(f"stroke set {body.copy_from} belongs to another video")
        set_id = s.strokes.add_manual_set(vid, body.name.strip())
        if body.copy_from is not None:
            s.strokes.copy_strokes(set_id, body.copy_from)
        return s.strokes.get_set(set_id)


@router.patch("/api/stroke-sets/{set_id}")
def patch_set(set_id: int, body: SetPatch):
    f = body.model_dump(exclude_unset=True, exclude_none=True)  # keys are SetPatch's fields only
    with session() as s:  # one transaction: the old best is cleared and the new one set together
        vid = s.strokes.get_set(set_id)["video_id"]
        if "name" in f:
            f["name"] = f["name"].strip()
        if f.get("is_best"):
            s.strokes.clear_best(vid)
        s.strokes.update_set(set_id, f)
        return s.strokes.get_set(set_id)


@router.delete("/api/stroke-sets/{set_id}", status_code=204)
def delete_set(set_id: int):
    with session() as s:
        s.strokes.get_set(set_id)
        s.strokes.delete_set(set_id)
    return Response(status_code=204)


@router.get("/api/stroke-sets/{set_id}/strokes")
def list_strokes(set_id: int):
    with session() as s:
        s.strokes.get_set(set_id)
        return s.strokes.strokes(set_id)


@router.post("/api/stroke-sets/{set_id}/strokes", status_code=201)
def create_stroke(set_id: int, body: Stroke):
    with session() as s:
        s.strokes.get_set(set_id)
        return s.strokes.get(s.strokes.add(set_id, body.model_dump()))


@router.patch("/api/strokes/{sid}")
def patch_stroke(sid: int, body: StrokePatch):
    with session() as s:
        s.strokes.get(sid)
        s.strokes.update(sid, body.model_dump(exclude_unset=True))  # keys are StrokePatch's fields only
        return s.strokes.get(sid)


@router.delete("/api/strokes/{sid}", status_code=204)
def delete_stroke(sid: int):
    with session() as s:
        s.strokes.get(sid)
        s.strokes.delete(sid)
    return Response(status_code=204)
