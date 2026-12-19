"""/api/videos/{id}/jobs, /api/jobs/{id}/cancel (TLD-0007): the API queues and cancels, the worker claims, runs and finishes."""
import time

from fastapi import APIRouter
from pydantic import BaseModel

from ricardovsky.app import App
from ricardovsky.domain.errors import Conflict

WORKER_TIMEOUT_S = 10  # the worker touches its heartbeat file every 2 s
NEEDS_POSE = {"objects"}  # steps that read the pose file (the strokes step fails in the worker instead, TLD-0012)
router = APIRouter()


class JobCreate(BaseModel):
    step: str


@router.post("/api/videos/{vid}/jobs", status_code=201)
def create_job(vid: int, body: JobCreate):
    ctx = App.get()
    with ctx.db.session() as s:
        video = s.videos.get(vid)
        if body.step in NEEDS_POSE and not ctx.data.pose_path(video["filename"]).is_file():
            raise Conflict(f"{body.step} needs the body pose: run Body pose first")
        return s.jobs.get(s.jobs.add(vid, body.step))


@router.get("/api/videos/{vid}/jobs")
def video_jobs(vid: int):
    """The latest job of each step ({step: job}), and whether the worker's heartbeat is fresh."""
    ctx = App.get()
    with ctx.db.session() as s:
        s.videos.get(vid)
        jobs = s.jobs.latest(vid)
    try:
        online = time.time() - ctx.data.heartbeat.stat().st_mtime < WORKER_TIMEOUT_S
    except FileNotFoundError:
        online = False
    return {"worker_online": online, "jobs": jobs}


@router.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: int):
    """queued -> cancelled at once; running -> cancelling, and the worker stops it at its next progress write."""
    with App.get().db.session() as s:
        s.jobs.get(jid)
        done = s.jobs.cancel(jid)
        job = s.jobs.get(jid)
    if not done:
        raise Conflict(f"job {jid} is already {job['status']}")
    return job
