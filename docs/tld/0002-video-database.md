# TLD-0002: Video and stroke database

**Status:** Implemented · **Date:** 2026-12-17 · **PR:** #4

## Goal

Persist what we know about each local video (player, date, tournament) and the strokes a human marks in it. This is the storage layer for the video library (TLD-0003) and stroke labelling (TLD-0004). Roadmap: phase 4 (web app). The labelled strokes also become the ground truth for phase 5 (evaluation) and for automatic stroke detection later.

## Scope

**In:** SQLite schema, a small data-access module, REST endpoints for videos and strokes, the `data/` folder mounted into the container, and API tests in CI.
**Out:** users and auth, a server database (Postgres), keypoint storage (TLD for phase 5), uploads through the UI (videos are dropped into `data/` by hand), and a tournaments table (text column until a feature needs more).

## Design

SQLite via the stdlib `sqlite3` module, with no ORM. The file is `data/ricardovsky.db`, next to the videos. It is local-only: `data/` is gitignored and holds copyrighted footage.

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
        REAL fps
        REAL duration_s
        INTEGER width
        INTEGER height
    }
    strokes {
        INTEGER id PK
        INTEGER video_id FK "NOT NULL, ON DELETE CASCADE"
        TEXT type "CHECK in stroke types"
        REAL start_s "NOT NULL"
        REAL end_s "NOT NULL, CHECK start_s < end_s"
        REAL contact_s "NULL, CHECK start_s <= contact_s <= end_s"
        TEXT notes
        TEXT created_at "default now"
    }
```

- **Stroke types** (`CHECK`): `serve`, `forehand`, `backhand`, `forehand_volley`, `backhand_volley`, `overhead`, `other`.
- **Time:** stored in seconds (`REAL`). Frame = `round(t × fps)`, derived when needed, so labels stay valid if a video is re-encoded at another frame rate.
- **Hand** lives on the player, because whether a shot is a forehand or backhand depends on it.
- **Schema:** one tracked file, `app/schema.sql`, versioned with `PRAGMA user_version`, tables declared `STRICT` so a wrong-typed value is rejected. On startup the app applies the steps it is missing, forward-only. Every connection sets `foreign_keys = ON` and WAL mode.
- **Video discovery:** `GET /api/videos` scans `data/` for `*.mp4|*.webm|*.mov`. It inserts new files and reads fps, duration and size with `opencv-python-headless`. A file deleted from disk keeps its row and labels, and the API reports `"exists": false`.

**API** (JSON; the contract TLD-0003/0004's UI is built against):

| Method | Path | Body / result |
|---|---|---|
| GET | `/api/videos` | `[{id, filename, exists, player, hand, played_on, tournament, fps, duration_s, width, height, stroke_count}]` |
| PATCH | `/api/videos/{id}` | `{player?, hand?, played_on?, tournament?}`. The player is matched by name and created if new. |
| GET | `/api/videos/{id}/file` | the video bytes; Range requests are supported so the browser can seek |
| GET | `/api/videos/{id}/strokes` | `[{id, type, start_s, end_s, contact_s, notes}]` ordered by `start_s` |
| POST | `/api/videos/{id}/strokes` | `{type, start_s, end_s, contact_s?, notes?}` → `201` and the stroke |
| PATCH / DELETE | `/api/strokes/{id}` | partial update / `204` |

A constraint violation returns `422` with a readable message.

**Docker:** `compose.yaml` bind-mounts `./data:/srv/data` (read-write), so videos and the DB survive rebuilds. The container user is uid 1000, so it can write the DB file.

## Alternatives considered

- **Postgres:** a server, credentials and a second container for one local user. Not worth it yet. If it's ever needed, the schema carries over almost as is.
- **SQLAlchemy/SQLModel:** an ORM for three tables is more code than the SQL.
- **JSON file per video:** simplest, but no constraints, no queries across videos, and risky concurrent writes.
- **ffprobe for metadata:** needs ffmpeg in the image (much bigger). OpenCV headless will be needed for inference anyway.

## Risks and open questions

- Stroke type list: decided as above; slice / drop shot become a later `variant` column, not types. `contact_s` stays optional. Tournament stays free text.
- A wrong fps from container metadata shifts frame numbers, but seconds stay correct.
- The bind mount ties the container to the checkout's `data/`. This is intended for local development.

## Acceptance criteria

- [x] With an empty `data/ricardovsky.db`, app start creates the schema (`PRAGMA user_version` = 1).
- [x] Dropping a video into `data/` makes it appear in `GET /api/videos` with fps and duration.
- [x] A stroke with `end_s <= start_s`, `contact_s` outside the window, or an unknown type is rejected with `422`.
- [x] Deleting a video row deletes its strokes. Deleting a player who still has videos is refused.
- [x] `GET /api/videos/{id}/file` answers a `Range` request with `206`.
- [ ] `test_api.py` covers the cases above on a temporary DB. It runs in CI.
- [x] Labels survive `make restart`.

## Rollout and rollback

Additive. A new DB file and new endpoints, existing ones untouched. Rollback = revert the PR. The DB file is local and stays on disk.

## Tasks

- [x] `app/schema.sql`, `app/db.py` (connect, migrate, queries), the endpoints in `app/main.py` (db-designer, db-manager)
- [x] `opencv-python-headless` in `app/requirements.txt`; `./data` bind mount in `compose.yaml`; `data/` in `.gitignore`; CI job `api` installs `app/requirements.txt` + `httpx2` and runs `test_api.py`; separate from `test` because ultralytics pulls `opencv-python` and both packages own `cv2/` (devops)
- [x] `test_api.py` with FastAPI's `TestClient` on a temporary `data/` dir
- *Runs as agent A on branch `video-db`, in parallel with agent B (TLD-0003/0004, UI only). Disjoint files.*

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| `schema.sql`, ER model, constraints | `db-designer` | agent A / `video-db` |
| `db.py` connection, migrations, queries, `test_api.py` | `db-manager` | agent A / `video-db` |
| API endpoints in `app/main.py` | `db-manager` | agent A / `video-db` |
| requirements, compose bind mount, `.gitignore`, CI | `devops` | agent A / `video-db` |
