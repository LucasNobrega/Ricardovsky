"""Ricardovsky web app: Home and Labelling pages (TLD-0005), health check, the video/stroke API (TLD-0002), pose files (TLD-0006),
video upload and pipeline jobs (TLD-0007; the worker runs the jobs on the host)."""
import errno
import logging
import os
import secrets
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import cv2
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from shared import db, files

STATIC = Path(__file__).parent / "static"
VIDEO_SUFFIXES = {".mp4", ".webm", ".mov"}
MAX_UPLOAD_BYTES = 1 << 30  # 1 GB per upload, the owner's limit (disk is 90 % full); a setting in TLD-0008
log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(_):
    db.migrate()  # a failing step raises: the app refuses to start
    for p in files.DATA.glob(".upload-*.part"):  # left by a restart mid-upload: up to 1 GB each, hidden
        p.unlink(missing_ok=True)
    yield


app = FastAPI(title="Ricardovsky", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.exception_handler(RequestValidationError)
def invalid_request(_: Request, exc: RequestValidationError):
    # FastAPI's default echoes each bad "input"; json.dumps refuses inf/nan there and the 422 became a 500
    errors = [{k: v for k, v in e.items() if k != "input"} for e in exc.errors()]
    return JSONResponse({"detail": jsonable_encoder(errors)}, status_code=422)


@app.exception_handler(sqlite3.IntegrityError)
def constraint_violation(_: Request, exc: sqlite3.IntegrityError):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/label", include_in_schema=False)
def label():
    return FileResponse(STATIC / "label.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/info")
def info():
    return {"name": app.title, "version": app.version, "phase": "prototype"}


# --- videos -------------------------------------------------------------------

VIDEO_SQL = """SELECT v.id, v.filename, p.name AS player, p.hand, v.played_on, v.tournament,
    v.fps, v.duration_s, v.width, v.height,
    (SELECT count(*) FROM strokes s WHERE s.video_id = v.id) AS stroke_count
    FROM videos v LEFT JOIN players p ON p.id = v.player_id"""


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


@app.get("/api/videos")
def list_videos():
    with db.session() as con:
        known = {r[0] for r in con.execute("SELECT filename FROM videos")}
        for f in sorted(files.DATA.iterdir()):
            if f.suffix.lower() not in VIDEO_SUFFIXES or f.name in known or not f.is_file():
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


@app.put("/api/videos/upload/{filename:path}", status_code=201)
async def upload_video(filename: str, request: Request):
    """Raw request body (no multipart) streamed to data/.upload-*.part, then linked to data/<filename> and probed."""
    if (os.path.basename(filename) != filename or filename.startswith(".") or "\x00" in filename
            or len(filename.encode()) > 255 or Path(filename).suffix.lower() not in VIDEO_SUFFIXES):
        raise HTTPException(422, "the name must be a plain file name (at most 255 bytes) ending in .mp4, .webm or .mov")
    dest = files.video_path(filename)
    # a row whose file is gone ("Missing" on Home) may be uploaded again: that restores the file
    if dest.exists():
        raise HTTPException(409, f"{filename} is already in data/")
    too_big = HTTPException(413, f"the upload limit is {MAX_UPLOAD_BYTES >> 30} GB")
    if int(request.headers.get("content-length") or 0) > MAX_UPLOAD_BYTES:
        raise too_big
    part = files.DATA / f".upload-{secrets.token_hex(8)}.part"  # hidden and not a video suffix: the scan skips it
    try:
        size = 0
        async with await anyio.open_file(part, "wb") as f:  # writes in a thread: the event loop keeps serving
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:  # a chunked body has no Content-Length: count while streaming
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


@app.patch("/api/videos/{vid}")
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


@app.get("/api/videos/{vid}/file")
def video_file(vid: int):
    with db.session() as con:
        path = files.video_path(get_video(con, vid)["filename"])
    if not path.is_file():
        raise HTTPException(404, f"{path.name} is no longer in data/")
    return FileResponse(path)  # Starlette answers Range requests with 206


@app.get("/api/videos/{vid}/pose")
def video_pose(vid: int):
    """The pose file the pose engine wrote for this video (TLD-0006, contract v1); its presence is the state."""
    with db.session() as con:
        name = get_video(con, vid)["filename"]
    poses = files.POSES.resolve()
    path = files.pose_path(name).resolve()
    if not path.is_relative_to(poses) or not path.is_file():  # the filename comes from the DB: never leave poses/
        raise HTTPException(404, f"no pose yet: make pose VIDEO=data/{name}")
    return FileResponse(path, media_type="application/json")


# --- jobs (TLD-0007): the API queues and cancels, the worker claims, runs and finishes ----------

JOB_SQL = "SELECT id, video_id, step, status, progress, message, created_at, started_at, finished_at FROM jobs"
WORKER_TIMEOUT_S = 10  # the worker touches files.HEARTBEAT every 2 s


class JobCreate(BaseModel):
    step: str


def get_job(con, jid):
    row = con.execute(JOB_SQL + " WHERE id = ?", (jid,)).fetchone()
    if row is None:
        raise HTTPException(404, f"job {jid} not found")
    return dict(row)


@app.post("/api/videos/{vid}/jobs", status_code=201)
def create_job(vid: int, body: JobCreate):
    with db.session() as con:
        get_video(con, vid)
        try:
            cur = con.execute("INSERT INTO jobs (video_id, step) VALUES (?, ?)", (vid, body.step))
        except sqlite3.IntegrityError as e:
            if "UNIQUE" not in str(e):  # unknown_step -> 422 by the handler above
                raise
            raise HTTPException(409, f"one_active_job: {body.step} is already queued or running for this video") from None
        return get_job(con, cur.lastrowid)


@app.get("/api/videos/{vid}/jobs")
def video_jobs(vid: int):
    """The latest job of each step ({step: job}), and whether the worker's heartbeat is fresh."""
    with db.session() as con:
        get_video(con, vid)
        rows = con.execute(JOB_SQL + " WHERE id IN (SELECT max(id) FROM jobs WHERE video_id = ? GROUP BY step)", (vid,))
        jobs = {r["step"]: dict(r) for r in rows}
    try:
        online = time.time() - files.HEARTBEAT.stat().st_mtime < WORKER_TIMEOUT_S
    except FileNotFoundError:
        online = False
    return {"worker_online": online, "jobs": jobs}


@app.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: int):
    """queued -> cancelled at once; running -> cancelling, and the worker stops it at its next progress write."""
    with db.session() as con:
        get_job(con, jid)
        done = con.execute(
            "UPDATE jobs SET status = iif(status = 'queued', 'cancelled', 'cancelling'),"
            " finished_at = iif(status = 'queued', strftime('%Y-%m-%dT%H:%M:%SZ', 'now'), NULL)"
            " WHERE id = ? AND status IN ('queued', 'running', 'cancelling')",
            (jid,),
        ).rowcount
        job = get_job(con, jid)
    if not done:
        raise HTTPException(409, f"job {jid} is already {job['status']}")
    return job


# --- strokes ------------------------------------------------------------------

STROKE_SQL = "SELECT id, type, start_s, end_s, contact_s, notes FROM strokes"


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


def get_stroke(con, sid):
    row = con.execute(STROKE_SQL + " WHERE id = ?", (sid,)).fetchone()
    if row is None:
        raise HTTPException(404, f"stroke {sid} not found")
    return dict(row)


@app.get("/api/videos/{vid}/strokes")
def list_strokes(vid: int):
    with db.session() as con:
        get_video(con, vid)
        return [dict(r) for r in con.execute(STROKE_SQL + " WHERE video_id = ? ORDER BY start_s", (vid,))]


@app.post("/api/videos/{vid}/strokes", status_code=201)
def create_stroke(vid: int, body: Stroke):
    with db.session() as con:
        get_video(con, vid)
        cur = con.execute(
            "INSERT INTO strokes (video_id, type, start_s, end_s, contact_s, notes) VALUES (?, ?, ?, ?, ?, ?)",
            (vid, body.type, body.start_s, body.end_s, body.contact_s, body.notes),
        )
        return get_stroke(con, cur.lastrowid)


@app.patch("/api/strokes/{sid}")
def patch_stroke(sid: int, body: StrokePatch):
    f = body.model_dump(exclude_unset=True)  # keys are StrokePatch's fields only
    with db.session() as con:
        get_stroke(con, sid)
        if f:
            con.execute(f"UPDATE strokes SET {', '.join(f'{k} = ?' for k in f)} WHERE id = ?", (*f.values(), sid))
        return get_stroke(con, sid)


@app.delete("/api/strokes/{sid}", status_code=204)
def delete_stroke(sid: int):
    with db.session() as con:
        get_stroke(con, sid)
        con.execute("DELETE FROM strokes WHERE id = ?", (sid,))
    return Response(status_code=204)
