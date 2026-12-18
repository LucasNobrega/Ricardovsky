# TLD-0007: Video upload and pipeline runs

**Status:** Implemented · **Date:** 2026-12-18 · **PR:** #9

## Goal

Make a video's processing a visible sequence of steps that the owner runs from the browser:
1. upload;
2. probe (already automatic);
3. body pose, which runs the model and writes the keypoints file;
4. racket, which comes later;
5. stroke labels.

Today pose needs `make pose` in a terminal.

Roadmap: phase 4 (web app), joining phase 1 and 3's models to it. It supersedes the "running pose from the browser" item in TLD-0006's Out list. Each later model (feet, racket, court) becomes one more step, not a new mechanism.

## Scope

**In:**
- uploading a video from Home;
- a `jobs` table;
- a host **worker** process that runs queued jobs on the GPU;
- a **Pipeline** panel on the Labelling page: each step's state, a Run / Re-run button, live progress, a **Cancel** button, the error when a step fails;
- a "Pose" column on Home.

**Out:**
- running several jobs at once (one GPU, one worker);
- a "Run all" button (there is one runnable step);
- the racket step itself (phase 3, shown disabled);
- GPU inside Docker (see Alternatives);
- deleting videos.

## Design

```mermaid
flowchart LR
  B[Browser] -->|PUT /api/videos/upload/name.mp4| API[FastAPI, container]
  B -->|POST /api/videos/id/jobs step=pose| API
  API -->|INSERT status=queued| DB[(data/ricardovsky.db)]
  W[worker.py, host .venv, GPU<br/>make worker] -->|claim oldest queued → running| DB
  W -->|track.py functions, progress every ~1 s| DB
  W -->|write .part then rename| P[data/poses/name.mp4.json]
  B -->|GET /api/videos/id/jobs, every 1 s while active| API
```

**Results are stored, not recomputed.** A run writes the raw and smoothed keypoints once to `data/poses/<file>.json` (contract v1, TLD-0006). Every later page view just reads that file, and only Run / Re-run computes again.

**Why a host worker.** The app container has no torch, and Docker here has no GPU runtime: the NVIDIA container toolkit isn't installed. The worker runs in the host `.venv`, like `make pose`. The container and the worker share one SQLite file through the `./data` bind mount. That is the same kernel and the same uid 1000, so WAL locking works.

**Data** (migration 2, `db-designer`):

```sql
CREATE TABLE jobs (
  id INTEGER PRIMARY KEY,
  video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  step TEXT NOT NULL CONSTRAINT unknown_step CHECK (step IN ('pose')),
  status TEXT NOT NULL DEFAULT 'queued' CONSTRAINT unknown_status
    CHECK (status IN ('queued','running','cancelling','done','failed','cancelled')),
  progress REAL NOT NULL DEFAULT 0 CONSTRAINT progress_is_fraction CHECK (progress BETWEEN 0 AND 1),
  message TEXT,             -- summary when done ("1341/1741 frames, 3 id switches"), error when failed
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
  started_at TEXT, finished_at TEXT
) STRICT;
CREATE UNIQUE INDEX one_active_job ON jobs(video_id, step) WHERE status IN ('queued','running','cancelling');
```

The partial unique index is what makes a second click while a job is active return `409`. Old jobs are kept as the video's run history.

**API:**
- `PUT /api/videos/upload/{filename}`: raw body, streamed to `data/.upload-*.part`, then renamed. Rules:
  - the name must be a plain basename ending in `.mp4`, `.webm` or `.mov`;
  - an existing file gives `409`;
  - the size limit is 1 GB (`413` above it; a constant until TLD-0008 makes it configurable);
  - the result is the new video row (it is probed as today).
  
  A raw body keeps `python-multipart` out of the app.
- `POST /api/videos/{id}/jobs` `{step: "pose"}` → `201` with the job, or `409` with `one_active_job`.
- `POST /api/jobs/{id}/cancel` → a queued job becomes `cancelled` at once; a running job becomes `cancelling`, and the worker stops it. `409` if the job has already finished.
- `GET /api/videos/{id}/jobs` → the latest job per step, plus `worker_online`. That flag is true when the worker's heartbeat file `data/.worker` is less than 10 s old.

**Worker** (`worker.py`, `make worker`, foreground):
- **Startup:** any job left `running` by a dead worker is set to `failed` with the message "worker restarted". One left `cancelling` is set to `cancelled`.
- **Loop:**
  1. Claim the oldest queued job atomically (`UPDATE … RETURNING`).
  2. Run `track.py`'s `detect → stitch → smooth → contract`, the same code and file as `make pose`. `detect` gains an optional progress callback (frame / frame count), written to the job about once a second. That write is `UPDATE … WHERE status = 'running'`. When it touches no row, the job was cancelled: the worker stops, deletes the `.part` file, keeps any previous pose file and sets `cancelled`.
  3. Write `poses/<file>.json.part`, then `os.replace` it, so the page never reads a half-written file.
  4. Mark the job `done` with its summary, or `failed` with the exception's last line.
- **Heartbeat:** touch `data/.worker` every 2 s.
- **Idle:** sleep 1 s.

**UI** (`ui-ux-designer`):

```
Home
├── [Upload video]   file picker (mp4, webm, mov) → progress bar (XHR upload progress) → opens /label?video=<new id>
└── videos table     + "Pose" column: — · queued · 43 % · ✓ · failed

Labelling page, "Pipeline" panel (collapsible, under the video, beside Details)
1 Video       ✓ 1280×720 · 23.976 fps · 72.6 s
2 Body pose   [Run]  →  queued [Cancel] (worker offline: run make worker)  →  ▓▓▓▓░░ 43 % [Cancel]  →  ✓ 18/12/2026 14:03 · 1341/1741 frames [Re-run]
              failed: <message> [Retry] · cancelled [Run]
3 Racket      coming in phase 3 (disabled)
4 Strokes     12 labelled (this page)
```

- While any job is queued or running, the panel polls every 1 s and stops when none is.
- When pose turns `done`, the page reloads the skeleton itself.
- The progress bar is a `<progress>` element with a text percentage, and state changes are announced through an `aria-live` region.

## Alternatives considered

- **GPU worker in Docker** (`nvidia-container-toolkit` plus a torch image): one `make deploy` would start everything. But it needs a `sudo` install on the host and an image of about 5 GB, and the disk is 90 % full. The jobs table and API stay the same, so moving the worker into a container later changes only how it is started.
- **App spawns `track.py` itself:** impossible from the container (no torch, no GPU). It would also tie a long GPU job to an HTTP worker process.
- **Celery / RQ + Redis:** a broker and a second service for one user and one GPU. SQLite already gives an atomic claim.
- **Server-sent events instead of polling:** live push, but a polling loop at 1 s is a few lines and only runs while a job is active.
- **Multipart upload (`UploadFile`):** it needs `python-multipart`. A raw `PUT` body streams just as well with the stdlib.
- **Running pose on the fly while the video plays:** the GTX 1060 does about 1 frame per frame of video. That leaves no room for zero-lag smoothing (which needs future frames) or for stitching across the whole clip. Results would also differ from run to run.

## Risks and open questions

- **Long videos.** The 72 s clip takes about 70 s on the GTX 1060, so a full match would take hours. Cancel stops a run within about a second, and stopping the worker marks it failed.
- **The worker isn't running.** Jobs wait in `queued` and the panel says so ("run `make worker`"). Nothing is lost.
- **SQLite across the bind mount:** two processes on one kernel, WAL, short transactions. Progress writes are about 1 per second. `busy_timeout` is set on both sides.
- **Uploads are local and private.** They go to `data/`, which is gitignored. The app binds 127.0.0.1 only. Uploaded broadcast footage is never committed or published.
- **Disk:** a 1 GB cap per upload (owner's decision); the disk is 90 % full. It becomes a setting in TLD-0008.

## Acceptance criteria

- [x] Upload from Home: the progress bar fills, the video appears in the table and opens on the Labelling page. A name that already exists, a bad extension or `../` is refused with a message.
- [x] Run on the Pipeline panel queues a job. With `make worker` running, the bar advances and the skeleton appears when it finishes, with no reload. A second Run while active is refused (`409`).
- [x] Without the worker, the step says it's waiting and names `make worker`. Starting the worker picks the job up.
- [x] Cancel on a queued job cancels it at once. Cancel on a running job stops the worker within about 2 s, leaves no `.part` file, and keeps the previous pose file if there was one. Run works again afterwards.
- [x] Killing the worker mid-job, then restarting it, leaves the job `failed` ("worker restarted"). Retry then completes it. A failing video (e.g. an unreadable file) shows the error.
- [x] Home shows the Pose column.
- [x] `test_api.py` covers:
  - upload: ok, duplicate, bad name, traversal, over 1 GB → `413`;
  - jobs: create, 409, latest per step, cancel (queued, running, finished → `409`), `worker_online`.

  A new `test_worker.py` covers the claim, the stale-`running` recovery, cancel mid-run and the atomic file write, with a fake step so it needs no GPU.
- [ ] Docs: architecture (worker, jobs table, API, flows), README (`make worker`), theory notes (job queues; SQLite concurrency). CI is green.

## Rollout and rollback

- Migration 2 only adds a table. Rolling back means reverting the PR; the `jobs` table is harmless if left behind.
- `make pose` keeps working, so the browser is an extra path, not a replacement.

## Tasks

- [x] **A: `jobs-api`.** Migration 2, the upload and jobs routes, `worker.py` plus the progress callback in `track.py`, `make worker`, `test_api.py` and `test_worker.py`, and the architecture and README updates.
- [x] **B: `pipeline-ui`.** Home: upload button and Pose column. Labelling: the Pipeline panel, polling and skeleton reload. Browser checks run against a fake worker that advances a job in the DB.
- A and B run **in parallel**, against the API above. A stacks on `pose-overlay`, and B stacks on A.
- Then the senior-engineer gate, and the PRs.

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| `jobs` table, constraints, partial index | `db-designer` | A / `jobs-api` |
| Migration 2, atomic claim, busy timeout, two processes on one file | `db-manager` | A / `jobs-api` |
| Worker, `make worker`, upload limits, the Docker GPU decision | `devops` | A / `jobs-api` |
| Progress callback in `detect`, same output as `make pose` | `cv-engineer` + `mlops` (params recorded per run) | A / `jobs-api` |
| Upload control, Pipeline panel, progress, live region | `ui-ux-designer` | B / `pipeline-ui` |
| Theory notes | `mentor` | A and B |
| Review before the PRs | `senior-engineer` | — |
