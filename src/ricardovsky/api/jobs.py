"""/api/videos/{id}/jobs, /api/jobs/{id}/cancel (TLD-0007)."""
from fastapi import APIRouter
from pydantic import BaseModel

from ricardovsky.app import App

router = APIRouter()


def jobs():
    return App.get().api.jobs


class JobCreate(BaseModel):
    step: str


@router.post("/api/videos/{vid}/jobs", status_code=201)
def create_job(vid: int, body: JobCreate):
    return jobs().queue(vid, body.step)


@router.get("/api/videos/{vid}/jobs")
def video_jobs(vid: int):
    return jobs().status(vid)


@router.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: int):
    return jobs().cancel(jid)
