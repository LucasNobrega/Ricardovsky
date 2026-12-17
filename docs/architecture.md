# Architecture

Ricardovsky has two halves that are not connected yet: a **web app** for browsing local tennis videos and labelling strokes, and an **offline tracking CLI** that draws a pose skeleton over a video. Labels from the web app become the ground truth for the tracking/biomechanics work later.

```mermaid
flowchart LR
    subgraph host["Workstation (Docker)"]
        UI["Browser UI<br/>app/static (vanilla JS)"] -- "fetch JSON / Range GET" --> API["FastAPI + uvicorn<br/>app/main.py"]
        API --> DB[("SQLite<br/>data/ricardovsky.db")]
        API -- "scan + probe (OpenCV headless)<br/>stream bytes" --> FILES["data/*.mp4|webm|mov"]
    end
    subgraph cli["Offline CLI (not wired to the web app)"]
        IN["video.mp4"] --> POSE["YOLO pose<br/>yolo26m-pose.pt"] --> TRACK["tracking<br/>(biggest person = near player)"] --> SMOOTH["gap fill +<br/>Savitzky-Golay"] --> OUT["out.mp4 (overlay)<br/>out.json (keypoints)"]
    end
    subgraph ci["GitHub Actions (ci.yml)"]
        T["test: ruff + test_track.py (CPU torch)"] & A["api: test_api.py"] & W["web: make deploy + smoke"] --> P["publish (main only)"] --> GHCR["ghcr.io/lucasnobrega/ricardovsky-web"]
    end
```

**Runtime:** `compose.yaml` runs one container, `ricardovsky-web`, on `127.0.0.1:8000`, with `./data` bind-mounted to `/srv/data`. The image (`python:3.12-slim`, non-root uid 1000, `HEALTHCHECK` on `/api/health`) has no torch. `compose.dev.yaml` adds a read-only `./app` mount and `uvicorn --reload` for `make dev`.

## Module map

| File | Responsibility |
|---|---|
| `app/main.py` | FastAPI app: serves the UI, health/info, video and stroke endpoints; maps `IntegrityError` to `422` |
| `app/db.py` | `connect()` (foreign keys on, WAL), per-request `session()`, forward-only `migrate()` keyed by `PRAGMA user_version` |
| `app/schema.sql` | the whole schema (version 1): tables, `CHECK` constraints, index |
| `app/static/index.html`, `app.js`, `style.css` | single page: library, player with frame stepping and timeline, metadata form, stroke labelling |
| `track.py` | CLI: pose detection + tracking, smoothing, overlay render, keypoints JSON |
| `test_api.py` / `test_track.py` | API tests on a temporary `data/` / smoothing self-check |
| `Dockerfile`, `compose.yaml`, `compose.dev.yaml`, `Makefile` | image, run config, dev override, commands |
| `.github/workflows/ci.yml` | CI on every PR, image publish on `main` |

## API

Copied from [TLD-0002](tld/0002-video-database.md); keep the two in sync. Also: `GET /` (the UI), `/static/*`, `GET /api/health`, `GET /api/info`.

| Method | Path | Body / result |
|---|---|---|
| GET | `/api/videos` | `[{id, filename, exists, player, hand, played_on, tournament, fps, duration_s, width, height, stroke_count}]` |
| PATCH | `/api/videos/{id}` | `{player?, hand?, played_on?, tournament?}`. The player is matched by name and created if new. |
| GET | `/api/videos/{id}/file` | the video bytes; Range requests are supported so the browser can seek |
| GET | `/api/videos/{id}/strokes` | `[{id, type, start_s, end_s, contact_s, notes}]` ordered by `start_s` |
| POST | `/api/videos/{id}/strokes` | `{type, start_s, end_s, contact_s?, notes?}` → `201` and the stroke |
| PATCH / DELETE | `/api/strokes/{id}` | partial update / `204` |

## Data model

From `app/schema.sql` (it wins on any disagreement). All tables are `STRICT`; times are seconds, frames are derived as `round(t × fps)`.

```mermaid
erDiagram
    players ||--o{ videos : "plays in"
    videos  ||--o{ strokes : "contains"
    players {
        INTEGER id PK
        TEXT name "UNIQUE NOT NULL"
        TEXT hand "right | left | NULL"
    }
    videos {
        INTEGER id PK
        TEXT filename "UNIQUE NOT NULL, relative to data/"
        INTEGER player_id FK "NULL, ON DELETE RESTRICT"
        TEXT played_on "ISO date, NULL"
        TEXT tournament "NULL"
        REAL fps "> 0"
        REAL duration_s "> 0"
        INTEGER width "> 0"
        INTEGER height "> 0"
    }
    strokes {
        INTEGER id PK
        INTEGER video_id FK "NOT NULL, ON DELETE CASCADE"
        TEXT type "serve | forehand | backhand | forehand_volley | backhand_volley | overhead | other"
        REAL start_s "NOT NULL"
        REAL end_s "NOT NULL, start_s < end_s"
        REAL contact_s "NULL, between start_s and end_s"
        TEXT notes
        TEXT created_at "UTC, default now"
    }
```

Index `strokes_video_start (video_id, start_s)` serves "strokes of a video in time order".

## Key flows

**Open a video and seek**

1. `GET /api/videos` scans `data/`, probes new files with OpenCV (fps, duration, size), inserts their rows, and returns the list.
2. Selecting one sets `#video=<id>` and points `<video>` at `/api/videos/{id}/file`.
3. On a seek, the browser sends `Range: bytes=…`. Starlette's `FileResponse` answers `206 Partial Content`, so the whole file is never downloaded.

**Label a stroke**

1. The user marks start `I`, contact `C`, and end `O`, picks a type `1`–`7`, and presses `Enter`.
2. `validate()` in `app.js` mirrors the `CHECK` constraints. It catches `start < end` and the contact window before any request is sent.
3. `POST /api/videos/{id}/strokes` → `INSERT`. SQLite enforces the type enum, the time order, and the foreign key.
4. `201` returns the stroke and the list reloads. A violated constraint returns `422` with its name (e.g. `end_after_start`). The UI shows it and keeps the marks.

## Where data lives

- `data/` holds the videos and `ricardovsky.db`. It is **local only**: gitignored, excluded from the Docker build context, and bind-mounted into the container, so it survives rebuilds. The footage is copyrighted and is never committed, pushed, or baked into an image.
- Model weights (`*.pt`) and tracking outputs (`out*.json`, `*.mp4`) are gitignored too.
- The image contains only `app/`. CI builds it from a clean checkout.

## Design decisions

- [TLD-0001](tld/0001-ci-cd.md): CI/CD with separate `test`/`api` jobs (the opencv wheels clash), web smoke test, and GHCR publish on `main`.
- [TLD-0002](tld/0002-video-database.md): SQLite via stdlib `sqlite3` with no ORM, constraints in the schema, videos discovered from `data/`, seconds instead of frames.
- [TLD-0003](tld/0003-video-library-player.md): video library and player in vanilla JS, with no build step.
- [TLD-0004](tld/0004-stroke-labeling.md): keyboard-first stroke labelling, with client validation mirroring the DB checks.
