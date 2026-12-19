"""/api/videos/{id}/jobs, /api/jobs/{id}/cancel (TLD-0007): the API queues and cancels, the worker claims, runs and finishes."""
import sqlite3
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ricardovsky.api.videos import get_video
from ricardovsky.storage import db, files

JOB_SQL = "SELECT id, video_id, step, status, progress, message, created_at, started_at, finished_at FROM jobs"
WORKER_TIMEOUT_S = 10  # the worker touches files.HEARTBEAT every 2 s
NEEDS_POSE = {"objects"}  # steps that read the pose file (the strokes step fails in the worker instead, TLD-0012)
router = APIRouter()


class JobCreate(BaseModel):
    step: str


def get_job(con, jid):
    row = con.execute(JOB_SQL + " WHERE id = ?", (jid,)).fetchone()
    if row is None:
        raise HTTPException(404, f"job {jid} not found")
    return dict(row)


@router.post("/api/videos/{vid}/jobs", status_code=201)
def create_job(vid: int, body: JobCreate):
    with db.session() as con:
        video = get_video(con, vid)
        if body.step in NEEDS_POSE and not files.pose_path(video["filename"]).is_file():
            raise HTTPException(409, f"{body.step} needs the body pose: run Body pose first")
        try:
            cur = con.execute("INSERT INTO jobs (video_id, step) VALUES (?, ?)", (vid, body.step))
        except sqlite3.IntegrityError as e:
            if "UNIQUE" not in str(e):  # unknown_step -> 422 by the app's IntegrityError handler
                raise
            raise HTTPException(409, f"one_active_job: {body.step} is already queued or running for this video") from None
        return get_job(con, cur.lastrowid)


@router.get("/api/videos/{vid}/jobs")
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


@router.post("/api/jobs/{jid}/cancel")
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
