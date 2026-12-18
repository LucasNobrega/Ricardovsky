# TLD-0009: Architecture and code structure

**Status:** Draft · **Date:** 2026-12-18 · **PR:** —

## Goal

Give the codebase a defined architecture and a layout that shows it: a frontend, a backend, engines, a worker and the code they share, each in its own directory with a written reason to exist and a rule for what it may import. Behaviour stays the same: same pages, same API, same pose file, same commands.

Roadmap: **cross-cutting**, outside the phase table. It prepares phases 2, 3 and 6 (feet, racket and court each become one more engine) and TLD-0008 (the config module needs a home both processes can import). Behaviour-preserving refactors normally skip the TLD; this one exists because the owner asked for the review and the target to be on record.

## Scope

**In:**
- a review of the current architecture;
- the target layout, its dependency rules, and how the two Python environments map onto it;
- a migration plan in small steps, one PR each, every test green after each.

**Out:**
- a framework change (FastAPI, vanilla JS and stdlib `sqlite3` stay);
- a build step or bundler for the frontend;
- new behaviour, new endpoints, schema changes;
- the GPU worker in Docker (TLD-0007 decided against it);
- packaging for PyPI.

## Design

### Review: where we are

The code is small (about 700 lines of Python and 1,000 of pages) and mostly clean inside each function. The trouble is where responsibilities meet:

- **`app/main.py` is the whole backend.** It holds the page routes, health, the exception handlers, the video and stroke routes, their SQL, their Pydantic bodies, the `data/` scan and the OpenCV probe. TLD-0007 adds upload, jobs and the worker heartbeat to the same file, which roughly doubles it.
- **`app/db.py` owns the storage location.** `DATA` is read from `RICARDOVSKY_DATA` at import time, so tests must set the env var before importing anything. The `data/` layout (`poses/<filename>.json`) is spelled out separately in `main.py`, in the `Makefile`, in a hint in `label.js`, and soon in `worker.py`.
- **`track.py` is a script that is also a library.** CLI parsing, YOLO detection, stitching, smoothing, the contract writer, the debug renderer, `git describe` and the console report share one module. It imports `ultralytics` at the top, so `test_track.py` needs torch installed just to test numpy functions. TLD-0007's worker imports this CLI script as its engine.
- **The pose contract v1 has no owner.** `contract()` in `track.py` writes it, `label.js` checks `version === 1`, and the docs describe it. Nothing in code names it as the interface between the engine and the UI.
- **Tests and scripts sit at the repo root**, next to infra files, and import by accident of the working directory.
- **Two environments with no structure behind them.** `ultralytics` pulls `opencv-python`, and the app pins `opencv-python-headless`. Both own `cv2/`, hence `requirements.txt` (host `.venv`) and `app/requirements.txt` (image, `.venv-app`). It is the right split, but the layout doesn't say which code runs in which environment.
- **`app/static/label.js`** (about 500 lines) mixes the player, the stroke badge, the skeleton drawing, the details form and the strokes list. It is the frontend's `main.py`.

### Target

```
frontend/              the pages: HTML, CSS, JS, no build step (was app/static/)
backend/               FastAPI app, runs in the image
  main.py              app, lifespan, exception handlers, page routes, health/info, include_router
  videos.py            /api/videos*: list (scan + probe), patch, file, pose, upload; its SQL and bodies
  strokes.py           /api/strokes*, /api/videos/{id}/strokes; its SQL and bodies
  jobs.py              /api/videos/{id}/jobs, /api/jobs/{id}/cancel (TLD-0007)
  requirements.txt     the image's pins (was app/requirements.txt)
engines/
  pose/                pure: video path + params in, contract v1 dict out
    detect.py          YOLO + BoT-SORT per frame, progress callback; the only file importing ultralytics
    stitch.py          near-player identity across id switches and cuts
    smooth.py          gap fill + Savitzky-Golay
    contract.py        contract v1: NAMES, SKELETON, VERSION, contract()
    pipeline.py        run(video, params, progress=None) -> dict: detect → stitch → smooth → contract
    render.py          debug burn-in video (the --render flag)
  requirements.txt     the host .venv pins (was requirements.txt)
worker/
  __main__.py          python -m worker: the job loop (TLD-0007); python -m worker pose VIDEO: one-shot, no DB
shared/                stdlib only: what the backend and the worker must agree on
  db.py, schema.sql    connect, session, migrate (was app/db.py, app/schema.sql)
  files.py             data/ root and layout (video_path, pose_path, heartbeat), write_atomic (.part + rename)
tests/
  test_api.py  test_pose.py  test_worker.py
```

**Why each module exists:**

| Module | Reason it exists | Deletion test |
|---|---|---|
| `frontend/` | The browser code is a separate program that talks to the backend only over HTTP | — |
| `backend/main.py` | One place builds the app, everything app-wide | — |
| `backend/videos.py`, `strokes.py`, `jobs.py` | One file per resource, with its routes, SQL and bodies together (locality) | Merging them back recreates today's `main.py` |
| `engines/pose/detect.py` | It is the torch/ultralytics boundary. The rest of the engine and its tests import without a GPU stack | Merging it back puts torch in every test import |
| `stitch.py`, `smooth.py` | Identity and time are the two CV concerns with their own tests | Could merge; kept apart because each has its own tests and its own knobs |
| `contract.py` | The engine ↔ UI interface, versioned in one place | Without it, the format is implicit again |
| `pipeline.py` | Two callers (worker loop, one-shot CLI) run the same sequence and build the same `params` record | Without it, the sequence is duplicated in both |
| `render.py` | A debug output with its own drawing code (cv2) | Could live in `worker`; kept with the engine because it draws engine data |
| `worker/` | The only process that runs engines on videos: from the queue or once from the command line | — |
| `shared/` | The backend and the worker are two processes in two environments that share one DB and one `data/`; this code must import in both | Without it, the worker imports `backend/` |
| `tests/` | Off the root; one file per top-level part, not per module | — |

**Deliberately not added:** a `repositories/` + `services/` + `schemas/` split in the backend. Each would be a pass-through with one caller, so by the deletion test it would earn nothing. The SQL is a few lines per route, so it stays next to its route. Scan and probe stay in `videos.py` until something else needs them. (Proposal: split out `backend/library.py` when `videos.py` passes about 300 lines, or when the worker needs `probe`.)

### Dependency rules

```mermaid
flowchart LR
  FE[frontend/<br/>browser] -- "HTTP /api/*, pose file contract v1" --> BE[backend/<br/>image env]
  BE --> SH[shared/<br/>stdlib only]
  WK[worker/<br/>host .venv] --> SH
  WK --> EN[engines/pose<br/>numpy, scipy, cv2, ultralytics]
  BE -. never .-> EN
  EN -. never .-> SH
```

- `frontend/` reaches the backend only over HTTP. Its two interfaces are the API table and contract v1.
- `backend/` imports `shared/`, never `engines/` or `worker/`. The image has no torch, so this rule is also physical.
- `worker/` imports `shared/` and `engines/`. It is the bridge between them.
- `engines/` imports no project package. Its input is a video path and explicit params, and its output is a dict, plus an optional progress callback. It has no DB, no `data/` layout and no config. That keeps it testable on synthetic arrays and reusable for racket and court.
- `shared/` uses the stdlib only, since both environments import it.
- Job statuses and stroke types stay as `CHECK` constraints in `schema.sql`. The DB is their single definition, so they aren't copied into a Python enum.

The rules get checked by one small test in `tests/test_pose.py`. It parses the imports of every `engines/**/*.py` with `ast` and fails on `backend`, `worker` or `shared`. The two CI environments already catch `backend → engines` (the import fails without torch).

### Environments and images

| Environment | Installs | Runs | Code it imports |
|---|---|---|---|
| App image (`Dockerfile`), `.venv-app` | `backend/requirements.txt` | uvicorn `backend.main:app`; `tests/test_api.py` | `backend/`, `shared/`, serves `frontend/` |
| Host `.venv` (torch cu126, GPU) | `engines/requirements.txt` + torch | `make worker`, `make pose`; `tests/test_pose.py`, `tests/test_worker.py` | `worker/`, `engines/`, `shared/` |

The Dockerfile copies `backend/ shared/ frontend/`, never `engines/` or `worker/`. The CI jobs keep their split: `api` (app env) and `test` → renamed `engine` (host env, CPU torch).

**Packaging: no `pyproject.toml`.** Everything runs from the repo root (`python -m worker`, `python -m tests.test_api`, uvicorn from `WORKDIR /srv`), so the imports resolve with no install step. A `pyproject` would need two optional-dependency groups for the two environments, and it can't express the torch index URL. It would add an editable install to every setup, with no publish target to justify it. Revisit if the project is ever installed somewhere other than its checkout. Ruff keeps its defaults (no config today).

### What changes for the owner

- `make deploy | dev | test | pose | worker` keep their names and arguments.
- `track.py ...` becomes `python -m worker pose VIDEO [-o OUT] [--render MP4]`, with the same flags. `make pose` hides the difference.
- URLs, API responses, the DB file and the pose file are byte-for-byte the same, except `params.commit`.

## Alternatives considered

- **Leave it flat and only split `main.py`:** this fixes the biggest file, but not the `track.py` CLI/library knot, the worker importing a script, or the shared layout. The owner asked for clear module boundaries.
- **Layered backend** (`api/`, `services/`, `repositories/`, `schemas/`): the textbook shape, but every layer would have one implementation and one caller. That means four files per resource for about 60 lines of logic. Per-resource modules give the same separation where it is real.
- **`src/` layout + `pyproject.toml`, installed in both environments:** stricter imports, but an install step in two environments and in CI, for a repo that is never installed. See Packaging.
- **The CLI stays in `engines/pose/__main__.py`:** the engine would read config and paths (TLD-0008), and the worker and CLI would be two adapters for the same run. Putting the one-shot in `worker/` gives the Run button and `make pose` the same code path.
- **`import-linter` for the rules:** it does the job, but it is a new dependency. One `ast` check covers the one rule that the environments don't already enforce.
- **Frontend framework or bundler:** out. Native ES modules (`<script type="module">`) split files with no build step (step 7).

## Risks and open questions

- **It collides with TLD-0007 in flight.** `jobs-api` and `pipeline-ui` are editing `app/main.py`, `track.py` and adding `worker.py` right now. Start this only after both are merged, or else every move becomes a rebase conflict.
- **Path breakage** in the Dockerfile, compose, CI, Makefile and README. Each step updates them in the same PR. CI's `web` job (build + healthcheck + smoke) catches the image side.
- **History.** Use `git mv` per file, in a commit with no other edits, so `git log --follow` and blame keep working. Old TLDs keep their old paths as history. `docs/architecture.md` is updated at every step.
- **The pose output must not change.** Step 5 diffs `contract()` JSON from the old `track.py` and from `python -m worker pose` on the same clip (ignoring `params.commit`), locally on the owner's footage, numbers only in the PR.
- Open: are the names `frontend/ backend/ engines/ worker/ shared/` right? (Alternatives: `web/`, `core/`. Proposal: keep these, since they name the role.)
- Open: should step 7 (splitting `label.js` into ES modules) be done now or skipped? (Proposal: do it, since TLD-0007 grows the page further.)
- Open: should the `engine` CI job drop the CPU torch install, now that `stitch`/`smooth`/`contract` tests no longer need it? It would need its own short pin list. (Proposal: not now.)

## Acceptance criteria

- [ ] The tree matches **Target**, and `app/`, `track.py` and the root `test_*.py` files are gone.
- [ ] Every module in the table holds only what its row says. `backend/main.py` has no SQL and no resource routes.
- [ ] The import-rule test passes and fails when a `from shared import …` is added to an engine file (checked once by hand).
- [ ] `make test` and CI (`engine`, `api`, `web`) are green after **every** step, not just the last.
- [ ] `test_api.py` passes unchanged except for imports. All pages, `/api/*` responses and the DB schema are unchanged.
- [ ] `python -m worker pose` on the owner's clip gives the same JSON as the old `track.py` (minus `params.commit`), and the worker loop produces the same file.
- [ ] `make deploy | dev | pose | worker` work. `docs/architecture.md` (module map, diagram, rules) and the README describe the new layout.

## Rollout and rollback

Each step is its own PR, stacked, and can be reverted alone. Nothing touches `data/` or the schema, so a rollback is always a plain revert. The image name and the port stay the same.

## Tasks

Each step is behaviour-preserving, has its own branch and PR stacked on the previous one, and starts after TLD-0007 is merged.

- [ ] **1: `tests/`.** `git mv` the tests, run them with `python -m tests.<name>`, and update the Makefile and CI.
- [ ] **2: `shared/`.** Move `db.py` and `schema.sql`. Add `files.py` (the `data/` root and layout, `write_atomic`). Point `main.py` and `worker.py` at it. Move `worker.py` to `worker/__main__.py`.
- [ ] **3: `backend/`.** Rename `app/` to `backend/`, split `main.py` into `videos.py`, `strokes.py` and `jobs.py` (`APIRouter`), and move `app/requirements.txt`. Update the Dockerfile, compose, CI and Makefile.
- [ ] **4: `frontend/`.** Move `app/static/` to `frontend/` (same URLs), and update the Dockerfile `COPY`.
- [ ] **5: `engines/pose/`.** Split `track.py`. The worker calls `pipeline.run`. `python -m worker pose` replaces the CLI, and `make pose` calls it. Move `requirements.txt` to `engines/`. Add the import-rule test and run the JSON diff.
- [ ] **6: docs.** A final `docs/architecture.md` pass, including the dependency diagram. (Each step also updates the lines it moved.)
- [ ] **7 (open question): `frontend/` ES modules.** Split `label.js` into `label.js` (page wiring, player, keys), `skeleton.js`, `strokes.js` and TLD-0007's `pipeline.js`, with `common.js` as a module.
- Steps 1–3 are sequential: they share the Makefile, CI and the Dockerfile. After step 3, **4+7** and **5** can run as parallel agents on separate branches (disjoint files).

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| Module boundaries, interfaces, deletion test, import rule | `codebase-design` | every step |
| 1, 2: tests move, `shared/` (db, layout, atomic write) | `db-manager`, `devops` (Makefile, CI) | agent A / `arch-tests`, `arch-shared` |
| 3: `backend/` split, Dockerfile/compose/CI paths | `devops` | agent A / `arch-backend` |
| 4, 7: `frontend/` move and ES modules, browser check of both pages | `ui-ux-designer` | agent B / `arch-frontend` |
| 5: `engines/pose/` split, `pipeline.run`, JSON identity check | `cv-engineer` + `mlops` (params record unchanged) | agent C / `arch-engines` |
| 6: architecture doc | the step's implementer | A |
| Review before each PR | `senior-engineer` | — |
