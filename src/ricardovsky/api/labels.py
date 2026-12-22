"""/api/labelling/* and /api/videos/{id}/frames/{n}.jpg (TLD-0026): the Training data page's tasks, frames, labels and
counts, each one call to LabelService."""
from typing import Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel, ConfigDict, Field

from ricardovsky.app import App
from ricardovsky.domain.racket_projection import fit

router = APIRouter()


class Projection(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    width: int = Field(gt=0, le=65536)
    height: int = Field(gt=0, le=65536)
    focal: float = Field(gt=0, le=1e6)
    points: list[tuple[float, float]] = Field(min_length=5, max_length=5)


@router.post("/api/labelling/racket/project")
def project_racket(body: Projection):
    """Stateless preview. The label and video never change."""
    if any(not (0 <= x <= body.width and 0 <= y <= body.height) for x, y in body.points):
        return None
    return fit(body.points, body.width, body.height, body.focal)


class LabelObject(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    box: tuple[float, float, float, float]  # x0, y0, x1, y1, source pixels
    points: list[tuple[float, float, int] | None]  # [x, y, v] or null, in the task's order


class Label(BaseModel):
    status: Literal["done", "skipped"]
    objects: list[LabelObject] = []
    source: Literal["manual", "guess"] = "manual"


def labels():
    return App.get().api.labels


@router.get("/api/labelling/tasks")
def tasks():
    return labels().tasks()


@router.get("/api/videos/{vid}/frames/{n}.jpg")
def frame_image(vid: int, n: int):
    return Response(labels().image(vid, n), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@router.get("/api/labelling/{task}/next")
def next_frame(task: str, video: int | None = None, mode: Literal["random", "strokes", "active", "sequential"] = "random",
               pending_video: int | None = None, pending_frame: int | None = None):
    pending = (pending_video, pending_frame) if pending_video is not None and pending_frame is not None else None
    return labels().next(task, video, mode, pending)


@router.get("/api/labelling/{task}/stats")
def stats(task: str):
    return labels().stats(task)


@router.get("/api/labelling/{task}/{vid}/timeline")
def timeline(task: str, vid: int):
    return labels().timeline(task, vid)


@router.get("/api/labelling/{task}/{vid}/{n}")
def get_frame(task: str, vid: int, n: int):
    return labels().frame(task, vid, n)


@router.put("/api/labelling/{task}/{vid}/{n}")
def put_frame(task: str, vid: int, n: int, body: Label):
    return labels().put(task, vid, n, body.status, [o.model_dump() for o in body.objects], body.source)
