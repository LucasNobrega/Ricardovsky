"""/api/videos*: the library, metadata, the file, its pose and objects files, upload (TLD-0002, 0006, 0007, 0011)."""
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ricardovsky.app import App

router = APIRouter()


def videos():
    return App.get().api.videos


Pick = tuple[int, float, float]  # frame, x, y in source pixels


class Picks(BaseModel):
    """Where the owner clicked on each player (#49): the pose step follows the person under each click."""
    near: list[Pick] = Field(default=[], max_length=50)
    far: list[Pick] = Field(default=[], max_length=50)


class VideoPatch(BaseModel):
    player: str | None = None
    hand: str | None = None
    played_on: str | None = None
    tournament: str | None = None
    camera: Literal["behind", "court", "side"] | None = None
    viewpoint: Literal["front", "rear", "side", "mixed"] | None = None
    recording: Literal["phone", "broadcast", "practice", "compilation", "other"] | None = None
    slowdown: float | None = Field(default=None, ge=1, le=1000, strict=True)
    player_person: Literal[0, 1] | None = None  # which of the pose file's people is the player (TLD-0035)


@router.get("/api/videos")
def list_videos():
    return videos().library()


@router.put("/api/videos/upload/{filename:path}", status_code=201)
async def upload_video(filename: str, request: Request):
    """Raw request body (no multipart), streamed."""
    length = int(request.headers.get("content-length") or 0)
    return await App.get().api.uploads.store(filename, length, request.stream())


@router.patch("/api/videos/{vid}")
def patch_video(vid: int, body: VideoPatch):
    f = {k: (v.strip() or None) if isinstance(v, str) else v for k, v in body.model_dump(exclude_unset=True).items()}
    return videos().update(vid, f)


@router.put("/api/videos/{vid}/picks")
def put_picks(vid: int, body: Picks):
    return videos().set_picks(vid, body.model_dump())


@router.get("/api/videos/{vid}/file")
def video_file(vid: int):
    return FileResponse(videos().file(vid))  # Starlette answers Range requests with 206


@router.get("/api/videos/{vid}/pose")
def video_pose(vid: int):
    return FileResponse(videos().pose_file(vid), media_type="application/json")


@router.get("/api/videos/{vid}/objects")
def video_objects(vid: int):
    return FileResponse(videos().objects_file(vid), media_type="application/json")
