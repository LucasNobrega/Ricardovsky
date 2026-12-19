"""Ricardovsky web app: Home and Labelling pages (TLD-0005), health check, the app-wide parts.
The resources live in videos.py (incl. pose files and upload), strokes.py and jobs.py (TLD-0007; the worker runs the jobs)."""
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ricardovsky import config
from ricardovsky.api import court, jobs, strokes, videos
from ricardovsky.storage import db, files

STATIC = Path(__file__).parents[3] / "web"  # the checkout's web/ (/srv/web in the image), served at /static/


@asynccontextmanager
async def lifespan(_):
    config.load()  # a bad ricardovsky.toml or env value raises: the app refuses to start (TLD-0008)
    db.migrate()  # a failing step raises: the app refuses to start
    for p in files.DATA.glob(".upload-*.part"):  # left by a restart mid-upload: up to 1 GB each, hidden
        p.unlink(missing_ok=True)
    yield


app = FastAPI(title="Ricardovsky", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def revalidate_pages(request: Request, call_next):
    """The pages and their modules revalidate (ETag) on every load: after a deploy no browser keeps running old JS."""
    response = await call_next(request)
    if request.url.path in ("/", "/label") or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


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


@app.get("/api/config")
def settings():
    """What the pages need from ricardovsky.toml: an allowlist, never paths or pose internals."""
    cfg = config.load()
    return {"ui": cfg["ui"], "upload": {k: cfg["upload"][k] for k in ("max_mb", "extensions")}}


app.include_router(videos.router)
app.include_router(jobs.router)
app.include_router(strokes.router)
app.include_router(court.router)
