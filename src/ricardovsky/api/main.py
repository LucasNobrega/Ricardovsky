"""Ricardovsky web app: create_app() puts together the Home, Labelling (TLD-0005) and Training data (TLD-0026) pages,
health and settings, and the resource routers (videos.py, strokes.py, court.py, jobs.py, labels.py), each thin over its
service in services.py."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ricardovsky.api import analytics, court, jobs, labels, review, strokes, videos
from ricardovsky.app import App
from ricardovsky.domain.errors import Conflict, Invalid, NoSpace, NotFound, TooLarge

STATIC = Path(__file__).parents[3] / "web"  # the checkout's web/ (/srv/web in the image), served at /static/


@asynccontextmanager
async def lifespan(_):
    ctx = App.get()
    ctx.settings  # noqa: B018 - a bad ricardovsky.toml or env value raises: the app refuses to start (TLD-0008)
    ctx.db.migrate()  # a failing step raises: the app refuses to start
    ctx.data.remove_uploads()  # left by a restart mid-upload
    yield


TITLE, VERSION = "Ricardovsky", "0.1.0"
STATUS = {NotFound: 404, Conflict: 409, TooLarge: 413, Invalid: 422, NoSpace: 507}
pages = APIRouter()


async def revalidate_pages(request: Request, call_next):
    """The pages and their modules revalidate (ETag) on every load: after a deploy no browser keeps running old JS."""
    response = await call_next(request)
    if request.url.path in ("/", "/label", "/review", "/training", "/analytics") or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def invalid_request(_: Request, exc: RequestValidationError):
    # FastAPI's default echoes each bad "input"; json.dumps refuses inf/nan there and the 422 became a 500
    errors = [{k: v for k, v in e.items() if k != "input"} for e in exc.errors()]
    return JSONResponse({"detail": jsonable_encoder(errors)}, status_code=422)


def domain_error(_: Request, exc: Exception):
    return JSONResponse({"detail": str(exc)}, status_code=STATUS[type(exc)])


@pages.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@pages.get("/label", include_in_schema=False)
def label():
    return FileResponse(STATIC / "label.html")


@pages.get("/review", include_in_schema=False)
def reviewing():
    return FileResponse(STATIC / "review.html")


@pages.get("/training", include_in_schema=False)
def training():
    return FileResponse(STATIC / "training.html")


@pages.get("/analytics", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "analytics.html")


@pages.get("/api/health")
def health():
    return {"status": "ok"}


@pages.get("/api/info")
def info():
    return {"name": TITLE, "version": VERSION, "phase": "prototype"}


@pages.get("/api/config")
def settings():
    """What the pages need from ricardovsky.toml: an allowlist, never paths or pose internals."""
    return App.get().settings.page()


def create_app():
    """The web app: the pages and /static, the resource routers, the error mapping."""
    app = FastAPI(title=TITLE, version=VERSION, lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.middleware("http")(revalidate_pages)
    app.add_exception_handler(RequestValidationError, invalid_request)
    for error in STATUS:
        app.add_exception_handler(error, domain_error)
    for router in (pages, analytics.router, videos.router, jobs.router, strokes.router, court.router, labels.router,
                   review.router):
        app.include_router(router)
    return app


app = create_app()  # uvicorn ricardovsky.api.main:app
