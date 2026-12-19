"""/api/videos*: the library (data/ scan + OpenCV probe), metadata, the file, its pose file, upload (TLD-0002, 0006, 0007)."""
import errno
import logging
import os
from pathlib import Path

import anyio
import cv2
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ricardovsky.app import App
from ricardovsky.domain.errors import Conflict, Invalid, NotFound

log = logging.getLogger("uvicorn.error")
router = APIRouter()


def suffixes():
    return {e.lower() for e in App.get().settings.upload.extensions}  # [upload] extensions (TLD-0008)


def as_video(video):
    # has_pose: a pose file exists, from a pipeline run or from make pose (which leaves no job behind)
    data = App.get().data
    return {**video, "exists": data.video_path(video["filename"]).is_file(), "has_pose": data.pose_path(video["filename"]).is_file()}


def probe(path):
    """(fps, duration_s, width, height), or None if OpenCV can't read the file."""
    cap = cv2.VideoCapture(str(path))
    try:
        fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    return (fps, frames / fps, w, h) if fps > 0 and frames > 0 and w > 0 and h > 0 else None


@router.get("/api/videos")
def list_videos():
    ctx = App.get()
    with ctx.db.session() as s:
        known, exts = s.videos.filenames(), suffixes()
        for f in sorted(ctx.data.root.iterdir()):
            if f.suffix.lower() not in exts or f.name in known or not f.is_file():
                continue
            meta = probe(f)
            if meta is None:  # ponytail: re-probed on every list call; store a status if files pile up
                log.warning("skipping %s: OpenCV can't read fps/duration/size", f.name)
                continue
            s.videos.add(f.name, meta)
        return [as_video(v) for v in s.videos.all()]


@router.put("/api/videos/upload/{filename:path}", status_code=201)
async def upload_video(filename: str, request: Request):
    """Raw request body (no multipart) streamed to data/.upload-*.part, then linked to data/<filename> and probed."""
    ctx = App.get()
    upload = ctx.settings.upload
    if (os.path.basename(filename) != filename or filename.startswith(".") or "\x00" in filename
            or len(filename.encode()) > 255 or Path(filename).suffix.lower() not in suffixes()):
        raise Invalid("the name must be a plain file name (at most 255 bytes) ending in " + ", ".join(upload.extensions))
    dest = ctx.data.video_path(filename)
    # a row whose file is gone ("Missing" on Home) may be uploaded again: that restores the file
    if dest.exists():
        raise Conflict(f"{filename} is already in data/")
    max_bytes = upload.max_mb << 20  # [upload] max_mb
    too_big = HTTPException(413, f"the upload limit is {upload.max_mb} MB")
    if int(request.headers.get("content-length") or 0) > max_bytes:
        raise too_big
    part = ctx.data.new_upload()
    try:
        size = 0
        async with await anyio.open_file(part, "wb") as f:  # writes in a thread: the event loop keeps serving
            async for chunk in request.stream():
                size += len(chunk)
                if size > max_bytes:  # a chunked body has no Content-Length: count while streaming
                    raise too_big
                await f.write(chunk)
        os.link(part, dest)  # unlike os.replace, never overwrites a file that appeared meanwhile
    except FileExistsError:
        raise Conflict(f"{filename} is already in data/") from None
    except OSError as e:
        if e.errno == errno.ENOSPC:  # the disk is 90 % full and uploads go up to 1 GB
            raise HTTPException(507, "the disk is full: free space in data/ and upload again") from None
        raise
    finally:
        part.unlink(missing_ok=True)  # also on 413 and on a dropped connection
    meta = await anyio.to_thread.run_sync(probe, dest)
    if meta is None:
        dest.unlink()
        raise Invalid(f"OpenCV can't read {filename}: not a video, or a codec it doesn't know")
    with ctx.db.session() as s:
        return as_video(s.videos.get(s.videos.add(filename, meta)))


class VideoPatch(BaseModel):
    player: str | None = None
    hand: str | None = None
    played_on: str | None = None
    tournament: str | None = None


@router.patch("/api/videos/{vid}")
def patch_video(vid: int, body: VideoPatch):
    f = {k: (v.strip() or None) if isinstance(v, str) else v for k, v in body.model_dump(exclude_unset=True).items()}
    with App.get().db.session() as s:
        pid = s.videos.player_id(vid)
        if "player" in f:
            pid = f["player"] and s.videos.player(f["player"])
        if f.get("hand") and pid is None:
            raise Invalid("hand belongs to the player: set a player first")
        if "hand" in f and pid is not None:
            s.videos.set_hand(pid, f["hand"])
        s.videos.update(vid, {k: f[k] for k in ("played_on", "tournament") if k in f} | {"player_id": pid})
        return as_video(s.videos.get(vid))


def filename(vid):
    with App.get().db.session() as s:
        return s.videos.get(vid)["filename"]


@router.get("/api/videos/{vid}/file")
def video_file(vid: int):
    path = App.get().data.video_path(filename(vid))
    if not path.is_file():
        raise NotFound(f"{path.name} is no longer in data/")
    return FileResponse(path)  # Starlette answers Range requests with 206


@router.get("/api/videos/{vid}/pose")
def video_pose(vid: int):
    """The pose file the pose engine wrote for this video (TLD-0006, contract v1); its presence is the state."""
    name, data = filename(vid), App.get().data
    path = data.inside(data.pose_path(name), data.poses)  # the filename comes from the DB: never leave poses/
    if path is None or not path.is_file():
        raise NotFound(f"no pose yet: make pose VIDEO=data/{name}")
    return FileResponse(path, media_type="application/json")


@router.get("/api/videos/{vid}/objects")
def video_objects(vid: int):
    """The ball and racket file the objects step wrote for this video (TLD-0011)."""
    name, data = filename(vid), App.get().data
    path = data.inside(data.objects_path(name), data.objects)  # never leave objects/
    if path is None or not path.is_file():
        raise NotFound("no ball track yet: run Ball and racket in the Pipeline panel")
    return FileResponse(path, media_type="application/json")
