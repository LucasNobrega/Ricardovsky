"""/api/videos*: the library (data/ scan + OpenCV probe), metadata, the file, its pose file, upload (TLD-0002, 0006, 0007)."""
import errno
import logging
import os
import secrets
from pathlib import Path

import anyio
import cv2
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ricardovsky import config
from ricardovsky.storage import db, files


def suffixes():
    return {e.lower() for e in config.load()["upload"]["extensions"]}  # [upload] extensions (TLD-0008)
log = logging.getLogger("uvicorn.error")
router = APIRouter()

VIDEO_SQL = """SELECT v.id, v.filename, p.name AS player, p.hand, v.played_on, v.tournament,
    v.fps, v.duration_s, v.width, v.height,
    b.id AS best_set_id, (SELECT count(*) FROM strokes s WHERE s.set_id = b.id) AS stroke_count  -- the best set's (TLD-0012)
    FROM videos v LEFT JOIN players p ON p.id = v.player_id
    LEFT JOIN stroke_sets b ON b.video_id = v.id AND b.is_best"""


def as_video(row):
    # has_pose: a pose file exists, from a pipeline run or from make pose (which leaves no job behind)
    return {**dict(row), "exists": files.video_path(row["filename"]).is_file(),
            "has_pose": files.pose_path(row["filename"]).is_file()}


def get_video(con, vid):
    row = con.execute(VIDEO_SQL + " WHERE v.id = ?", (vid,)).fetchone()
    if row is None:
        raise HTTPException(404, f"video {vid} not found")
    return row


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
    with db.session() as con:
        known, exts = {r[0] for r in con.execute("SELECT filename FROM videos")}, suffixes()
        for f in sorted(files.DATA.iterdir()):
            if f.suffix.lower() not in exts or f.name in known or not f.is_file():
                continue
            meta = probe(f)
            if meta is None:  # ponytail: re-probed on every list call; store a status if files pile up
                log.warning("skipping %s: OpenCV can't read fps/duration/size", f.name)
                continue
            add_video(con, f.name, meta)
        return [as_video(r) for r in con.execute(VIDEO_SQL + " ORDER BY v.filename")]


def add_video(con, filename, meta):
    con.execute(
        "INSERT INTO videos (filename, fps, duration_s, width, height) VALUES (?, ?, ?, ?, ?)"
        " ON CONFLICT (filename) DO NOTHING",
        (filename, *meta),
    )
    return con.execute("SELECT id FROM videos WHERE filename = ?", (filename,)).fetchone()[0]


@router.put("/api/videos/upload/{filename:path}", status_code=201)
async def upload_video(filename: str, request: Request):
    """Raw request body (no multipart) streamed to data/.upload-*.part, then linked to data/<filename> and probed."""
    upload = config.load()["upload"]
    if (os.path.basename(filename) != filename or filename.startswith(".") or "\x00" in filename
            or len(filename.encode()) > 255 or Path(filename).suffix.lower() not in suffixes()):
        raise HTTPException(422, "the name must be a plain file name (at most 255 bytes) ending in "
                                 + ", ".join(upload["extensions"]))
    dest = files.video_path(filename)
    # a row whose file is gone ("Missing" on Home) may be uploaded again: that restores the file
    if dest.exists():
        raise HTTPException(409, f"{filename} is already in data/")
    max_bytes = upload["max_mb"] << 20  # [upload] max_mb
    too_big = HTTPException(413, f"the upload limit is {upload['max_mb']} MB")
    if int(request.headers.get("content-length") or 0) > max_bytes:
        raise too_big
    part = files.DATA / f".upload-{secrets.token_hex(8)}.part"  # hidden and not a video suffix: the scan skips it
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
        raise HTTPException(409, f"{filename} is already in data/") from None
    except OSError as e:
        if e.errno == errno.ENOSPC:  # the disk is 90 % full and uploads go up to 1 GB
            raise HTTPException(507, "the disk is full: free space in data/ and upload again") from None
        raise
    finally:
        part.unlink(missing_ok=True)  # also on 413 and on a dropped connection
    meta = await anyio.to_thread.run_sync(probe, dest)
    if meta is None:
        dest.unlink()
        raise HTTPException(422, f"OpenCV can't read {filename}: not a video, or a codec it doesn't know")
    with db.session() as con:
        return as_video(get_video(con, add_video(con, filename, meta)))


class VideoPatch(BaseModel):
    player: str | None = None
    hand: str | None = None
    played_on: str | None = None
    tournament: str | None = None


@router.patch("/api/videos/{vid}")
def patch_video(vid: int, body: VideoPatch):
    f = {k: (v.strip() or None) if isinstance(v, str) else v for k, v in body.model_dump(exclude_unset=True).items()}
    with db.session() as con:
        row = con.execute("SELECT player_id FROM videos WHERE id = ?", (vid,)).fetchone()
        if row is None:
            raise HTTPException(404, f"video {vid} not found")
        pid = row[0]
        if "player" in f:
            pid = None
            if f["player"]:
                con.execute("INSERT INTO players (name) VALUES (?) ON CONFLICT (name) DO NOTHING", (f["player"],))
                pid = con.execute("SELECT id FROM players WHERE name = ?", (f["player"],)).fetchone()[0]
        if f.get("hand") and pid is None:
            raise HTTPException(422, "hand belongs to the player: set a player first")
        if "hand" in f and pid is not None:
            con.execute("UPDATE players SET hand = ? WHERE id = ?", (f["hand"], pid))
        cols = {k: f[k] for k in ("played_on", "tournament") if k in f} | {"player_id": pid}
        con.execute(  # column names come from the fixed tuple above
            f"UPDATE videos SET {', '.join(f'{k} = ?' for k in cols)} WHERE id = ?", (*cols.values(), vid)
        )
        return as_video(get_video(con, vid))


@router.get("/api/videos/{vid}/file")
def video_file(vid: int):
    with db.session() as con:
        path = files.video_path(get_video(con, vid)["filename"])
    if not path.is_file():
        raise HTTPException(404, f"{path.name} is no longer in data/")
    return FileResponse(path)  # Starlette answers Range requests with 206


@router.get("/api/videos/{vid}/pose")
def video_pose(vid: int):
    """The pose file the pose engine wrote for this video (TLD-0006, contract v1); its presence is the state."""
    with db.session() as con:
        name = get_video(con, vid)["filename"]
    poses = files.POSES.resolve()
    path = files.pose_path(name).resolve()
    if not path.is_relative_to(poses) or not path.is_file():  # the filename comes from the DB: never leave poses/
        raise HTTPException(404, f"no pose yet: make pose VIDEO=data/{name}")
    return FileResponse(path, media_type="application/json")


@router.get("/api/videos/{vid}/objects")
def video_objects(vid: int):
    """The ball (and later racket) file the objects step wrote for this video (TLD-0011)."""
    with db.session() as con:
        name = get_video(con, vid)["filename"]
    path = files.objects_path(name).resolve()
    if not path.is_relative_to(files.OBJECTS.resolve()) or not path.is_file():  # never leave objects/
        raise HTTPException(404, "no ball track yet: run Ball and racket in the Pipeline panel")
    return FileResponse(path, media_type="application/json")
