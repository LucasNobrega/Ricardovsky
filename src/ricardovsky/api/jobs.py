"""/api/videos/{id}/jobs, /api/jobs/{id}/cancel (TLD-0007), /api/jobs for every video (TLD-0043)."""
from fastapi import APIRouter
from pydantic import BaseModel, Field

from ricardovsky.app import App

router = APIRouter()


def jobs():
    return App.get().api.jobs


class JobCreate(BaseModel):
    step: str


class RunAll(BaseModel):
    video_ids: list[int] = Field(min_length=1)
    court: bool = False


@router.post("/api/videos/{vid}/jobs", status_code=201)
def create_job(vid: int, body: JobCreate):
    return jobs().queue(vid, body.step)


@router.get("/api/videos/{vid}/jobs")
def video_jobs(vid: int):
    return jobs().status(vid)


@router.get("/api/jobs")
def active_jobs():
    return jobs().active()


@router.post("/api/jobs", status_code=201)
def run_all(body: RunAll):
    return jobs().queue_all(body.video_ids, body.court)


@router.post("/api/jobs/cancel")
def cancel_queued():
    return jobs().cancel_queued()


@router.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: int):
    return jobs().cancel(jid)
