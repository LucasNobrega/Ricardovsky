# Architecture

See [algorithm architecture](algorithms/README.md) for the current processing stages, selectable algorithms and the proposed motion reconstruction engine. This document covers how the application runs, stores and serves those results.

The models (what each is, how it is labelled, trained, judged and promoted) and the delivery pipeline (CI, CD, continuous training) are in [mlops.md](mlops.md).

Ricardovsky has two halves: a **web app** for uploading and browsing local tennis videos and labelling strokes, and the **tracking pipeline** that writes the near player's keypoints per frame. The pipeline runs on the host GPU, either from the browser (the app queues a job, the worker runs it) or by hand with `make pose`. Both halves meet in `data/`: the jobs table in the shared SQLite file, and the keypoints in `data/poses/`, which the Labelling page draws as a skeleton over the video. Labels from the web app become the ground truth for the tracking/biomechanics work later.

```mermaid
flowchart LR
    subgraph host["Workstation (Docker)"]
        UI["Home, Strokes, Racket and Analytics<br/>web/ (vanilla JS)"] -- "fetch JSON / Range GET" --> API["FastAPI + uvicorn<br/>api/"]
        API -- "jobs: queue, cancel, read" --> DB[("SQLite (WAL)<br/>data/ricardovsky.db")]
        API -- "upload, scan + probe (OpenCV headless)<br/>stream bytes" --> FILES["data/*.mp4|webm|mov"]
    end
    subgraph gpu["Host .venv, GPU (systemd user service ricardovsky-worker / make pose)"]
        WK["worker/<br/>claim, progress, finish"] --> RUN["engines/pose<br/>PosePipeline.run()"]
        IN["data/clip.mp4"] --> RUN
        RUN --> POSE["YOLO pose<br/>yolo26m-pose.pt"] --> TRACK["BoT-SORT +<br/>near-player stitching"] --> SMOOTH["gap fill +<br/>Savitzky-Golay"] --> OUT["data/poses/clip.mp4.json<br/>(out.mp4 with --render)"]
    end
    WK -- "same file through the ./data bind mount" --> DB
    API -- "GET /pose" --> OUT
    subgraph ci["GitHub Actions (ci.yml)"]
        T["engine: ruff + tests/test_pose.py + test_worker.py (CPU torch)"] & A["api: tests/test_api.py"] & W["web: make deploy + smoke"] --> P["publish (main only)"] --> GHCR["ghcr.io/lucasnobrega/ricardovsky-web"]
    end
```

**Runtime:** `compose.yaml` runs one container, `ricardovsky-web`, on `127.0.0.1:8000`, with `./data` bind-mounted to `/srv/data`. The image (`python:3.12-slim`, non-root uid 1000, `HEALTHCHECK` on `/api/health`) has no torch. `compose.dev.yaml` adds read-only `./src` and `./web` mounts and `uvicorn --reload` for `make dev`. The **worker** is not in a container: Docker here has no GPU runtime, so it runs `python -m ricardovsky.worker` in the host `.venv` ([TLD-0007](tld/0007-video-pipeline-runs.md)). `make deploy` (and `make dev`) start it after the app is healthy, as the systemd user service `ricardovsky-worker` ([TLD-0013](tld/0013-managed-worker.md)): `python -m ricardovsky.worker service` writes `~/.config/systemd/user/ricardovsky-worker.service` (this checkout, the `.venv` interpreter, the absolute data dir, `Restart=on-failure`) and restarts it, so new code and settings load. `make down` stops it, `make status` shows it, `make worker-logs` follows its journal; `make worker` still runs it in the foreground for debugging. `[worker] host` says where it runs; only `"local"` until phase 2 (another machine, through the API and an SSH tunnel). Both processes open the same SQLite file through the bind mount (same kernel, same uid 1000), so WAL locking works between them.

## Layout and dependency rules

The code is one package, `src/ricardovsky/` (src layout, `pyproject.toml`, installed with `pip install --no-deps -e .` in each venv), and the pages are in `web/` ([TLD-0009](tld/0009-architecture-and-code-structure.md), moved by [TLD-0015](tld/0015-object-oriented-structure.md)). Paths below without a top folder are under `src/ricardovsky/`.

```
web/                      the pages: HTML, CSS, native ES modules, no build step; served at /static/
src/ricardovsky/
  api/                    FastAPI app (image env): main.py + one module per resource (videos, strokes, jobs, court)
  app.py                  the composition root: App.get() builds the shared objects (DataDir, Database, Settings, the API's
                          services, the worker's steps with the algorithms the settings name)
  registry.py             @register(kind, name): every algorithm, chosen by name in ricardovsky.toml
  config.py               settings (typed Settings), stdlib only
  storage/                stdlib only: Database (database.py, migrations/*.sql), the repositories (repos.py), DataDir (data_dir.py)
  domain/                 the court model (court.py), Court, Camera and Net (geometry.py, numpy + OpenCV), the player on
                          the court (movement.py), errors
  worker/                 python -m ricardovsky.worker: Worker (the job loop), the Step classes, cli.py (pose VIDEO, eval-strokes, ...)
  engines/                the algorithms (host env), per task an abstract base.py + implementations: pose/, court/, ball/,
                          racket/, strokes/
tests/                    one file per part, run as python -m tests.<name> from the repo root
```

```mermaid
flowchart LR
  FE[web/<br/>browser] -- "HTTP /api/*, pose file contract v1" --> BE[api/<br/>image env]
  BE --> SH[config, storage/, domain/<br/>stdlib only]
  WK[worker/<br/>host .venv] --> SH
  WK --> EN[engines/<br/>numpy, scipy, cv2, ultralytics]
  BE -. never .-> EN
  EN -. never .-> SH
```

- `web/` reaches the backend only over HTTP: the API table below and contract v1.
- `api/` imports `config`, `storage/` and `domain/`, never `engines/` or `worker/`. The image has no torch, so the rule is also physical.
- `worker/` imports `config`, `storage/`, `domain/` and `engines/`; it is the only bridge between them.
- `engines/` imports only itself, `registry` and `domain/`: no DB, no `data/` layout, no config. `tests/test_pose.py` checks this with `ast`.
- **Worker pipelines** use `[worker] pipeline` to select a [registered strategy](../src/ricardovsky/worker/pipelines.py). The default `baseline` keeps per-frame measurements. Choose `motion` for the original engine settings and tracking workflow described below. See the [algorithm inventory](algorithms/current-pipeline.md#detection-baseline) for the mapping.
- **Strategies** ([TLD-0015](tld/0015-object-oriented-structure.md)): each engine section of `ricardovsky.toml` (`[pose]`, `[court]`, `[ball]`, `[racket]`, `[strokes]`) names its implementations (`config.ENGINES`, e.g. `[court] detector = "line_fit"`) next to their parameters; `App.engines(section)` looks each name up in the registry and builds it with its `Params`, so a new algorithm is one registered class and one name in the file. **No algorithm is deleted** ([TLD-0032](tld/0032-algorithm-tables.md)): a replaced one stays registered, and the file switches back by name. A section's flat keys are shared, each implementation taking its own fields; one that only an unselected implementation has is kept, unused. `[<section>.<name>]` holds one implementation's own values over the file's flat ones; the env and the CLI overrides win over both. Every table is checked, selected or not. The outputs record what made them: the pose file's and objects file's `params` (with `racket_tracker`), and each stroke set's `params.spotter`. The eval commands score any implementation (`eval-strokes --spotter`, `eval-racket --tracker`, or any `RICARDOVSKY_<SECTION>_<KEY>`). A wrong name or parameter stops the worker at start, naming the key. ruff's complexity limit (C901, 10) keeps every function a sequence of named stages.
- `config`, `app` and `storage/` use the stdlib only, `domain/` adds numpy and OpenCV (in both environments). None of them, nor `api/`, imports `engines/` or `worker/`: `tests/test_pose.py` checks it with `ast`.
- Only `storage/` holds SQL and sees `sqlite3`: the services (`api/services.py`) and the worker call the repositories of one `Database.session()`; routers hold neither SQL nor rules. A missing row raises `NotFound`, a refused constraint `Invalid`, and `api/main.py` maps them (and `TooLarge`, `NoSpace`) to 404/409/422/413/507 in one handler.
- Job statuses and stroke types are `CHECK` constraints in the schema, their single definition.

| Environment | Installs | Runs | Imports |
|---|---|---|---|
| App image (`Dockerfile`), `.venv-app` | `requirements-app.txt` | uvicorn `ricardovsky.api.main:app`; `tests/test_api.py` | `api/`, `config`, `storage/`, `domain/`; serves `web/` |
| Host `.venv` (torch cu126, GPU) | `requirements-engine.txt` + torch | the worker service (`make deploy`), `make worker`, `make pose`; `tests/test_pose.py`, `tests/test_worker.py` | `worker/`, `engines/`, `config`, `storage/`, `domain/` |

The two environments exist because `ultralytics` pulls `opencv-python` and the app pins `opencv-python-headless`, and both own `cv2/`. No `pyproject.toml`: everything runs from the repo root, so imports resolve with no install step.

## Module map

| File | Responsibility |
|---|---|
| `web/index.html`, `js/home.js` | Home page, entry module: builds `LibraryTable` and `TypeTotals` (`js/panels/library.js`: the video table with a Pose column and a "Label" link per video, totals per stroke type) and `Uploader` (`js/panels/upload.js`: Upload video, XHR with progress, `[upload]` limits checked first, then the Labelling page with `?check=1`); How to film, the capture guide ([TLD-0025](tld/0025-capture-guide.md)) |
| `web/label.html`, `js/label.js` | Labelling page, entry module (~40 lines): builds the page's objects below and wires them; selecting a video calls `open(video)` on each |
| `web/analytics.html`, `js/analytics.js`, `js/panels/experiment-results.js` | [Dataset and experiment dashboard](tld/0038-analytics.md) at `/analytics`. `GET /api/analytics` aggregates manual label counts and reads saved metrics without loading engines. |
| `web/training.html`, `js/training.js` | Training data page ([TLD-0026](tld/0026-training-data-page.md)), one module: `FrameEditor`, the frame the server decoded on a canvas, every object of the task as a box and its named points (the model's guess dashed), drag to draw and edit, the keys, wheel zoom, the next frame fetched while you label, the counts |
| `web/review.html`, `js/review.js` | Review page ([TLD-0039](tld/0039-stroke-review-queue.md)): one looping clip per disagreement between the held-out check and the labels, answered with one key. The queue's order and what each answer saves are in `js/stroke-review.js` |
| `api/failures.py`, `js/panels/stroke-failures.js` | [TLD-0047](tld/0047-stroke-failures.md): the same disagreements counted by video, player, camera and stroke type, in `GET /api/analytics` as `stroke_failures` |
| `api/review.py`, `worker/check.py` | The review queue and its answers, matched by `domain/matching.py`, which the evaluator shares; `make check-strokes`, which reads each labelled video with a net that never trained on it and saves the result as an automatic set (`params.check`) |
| `web/js/api.js` | `ApiClient` ([TLD-0015](tld/0015-object-oriented-structure.md)): every request; a failure throws with the server's detail and status; `file()` reads a result file (null on 404), `upload()` the raw PUT with progress |
| `web/js/player.js` | `Player`: the `<video>`, frames (`frameOf`, `seekFrame`, `step`), the transport controls and the clock; `frameListeners` get the frame on screen (rVFC, else `timeupdate`), `tickListeners` each clock update |
| `web/js/overlay.js` | `Overlay` and `Layer`: the box over the picture, its canvases (device pixels) and the layer toggles (kept in `localStorage`); `draw(frame)` clears the canvases and draws every layer in order. A layer is one class with `load(video)` and `draw(frame)`, added with `overlay.add()` |
| `web/js/layers/` | `SkeletonLayer` (the pose file, contract v1, on the pose canvas: the near player, the far one or both, by the Players select, [TLD-0022](tld/0022-both-players.md)); `CourtLayer` + `NetDrawer` ([TLD-0014](tld/0014-court-geometry.md): the court of the shot on screen under the skeleton, gliding to the next shot's across a camera move (the API's `glide`, [TLD-0021](tld/0021-court-follows-the-camera.md); not while editing), the division under the net dashed and the net white); `BallLayer` and `RacketLayer` ([TLD-0011](tld/0011-ball-and-racket-tracking.md), one `ObjectsFile` fetch, their canvas over the skeleton: the ball as a dot with a fading 0.3 s trail, filled points hollow, a ring at each bounce (solid) or hit (dashed); the near racket's head and shaft, dark-outlined, low-confidence points faded); `PlaySkipper` ([TLD-0024](tld/0024-trim-dead-time.md), #52: the file's rallies as a band under the timeline, and Skip dead time, which jumps from outside a rally to the next one while playing); `StrokeBadges` (the stroke and contact badges) |
| `web/js/panels/` | `StrokeStore` (the video's stroke sets and the strokes of the set shown) with `StrokeEditor` (type picker, marks, Save), `StrokeSets` (New, Copy, Rename, Set as best, Delete, Compare with) and `StrokeList` (the list, the timeline bars, a thin second lane for the compared set, Loop); `CourtEditor` (the shot line, Edit court: drag a point and the server re-fits, Place, Reset to auto, Remove); `PipelinePanel` (Run / Cancel / progress per step, polls only while a job is active, reloads what a finished job wrote); `CourtMap` ([TLD-0017](tld/0017-player-on-court.md), [TLD-0018](tld/0018-movement-stats.md): the court from above, near baseline at the bottom, a heatmap of the feet in 0.5 m cells drawn once, a dot at the frame on screen, the path of the stroke under the playhead with a ring at contact; the video's movement stats and that stroke's below it; reloads after a pose or court job, a court edit and every stroke load); `VideoSwitcher` (`?video=<id>`; the search bar under the nav, a combobox over `search.js`) and `MetadataForm` ; `PlayerPicker` ([TLD-0023](tld/0023-pick-the-player.md), [TLD-0041](tld/0041-select-the-player.md): Select player / Select far player boxes the pose file's `detections` in the frame shown, a click or a letter button stores the pose step's seed; also a layer; `js/people.js` finds the person under a click by the worker's rule and the gaps in the track) ; `CameraCheck` ([TLD-0025](tld/0025-capture-guide.md): Check camera, run by itself after an upload) ; `MotionPanel` (`panels/motion.js`, [TLD-0029](tld/0029-motion-model.md): under the court map, the stroke under the playhead: each chain segment's angular speed over it, scaled to its own peak, a dot at the peak, a line at contact and at the playhead; its measures below) |
| `web/js/keyboard.js` | `Shortcuts`: the labelling keys, off while typing; in Live mode (L) Q W E A S D go to `Live`, with their keyup; Backspace, in either mode, deletes the last stroke added |
| `web/js/search.js` | The Strokes page's video search: `search(videos, query)` every query word matching a word of the name, player, tournament or date (exact > start of a word > a typo, 1 in 4+ letters, 2 in 8+ > inside a word), accents, case, camelCase and letter-digit runs split; `marks()` the matched starts to highlight. Imports nothing, so `node tests/test_search.mjs` loads it |
| `web/js/panels/run-all.js` | `RunAll` ([TLD-0043](tld/0043-run-all-steps.md)): Run all steps, for the open video in the Pipeline panel and for the ticked videos on Home; what a run replaces and a rough time (`pipeline-timing.js`), the queue over every video, Cancel all queued |
| `web/js/live.js`, `LiveView` in `panels/strokes.js` | Live labelling ([TLD-0030](tld/0030-live-stroke-labelling.md)): a stroke key held while the video plays is one stroke, keydown to keyup, both shifted back by `[ui] live_lag_s` × the playback rate, no contact; saved into the set shown if it's manual, else a new manual set `Live dd/mm`; Backspace and **Delete last** delete the newest stroke in `StrokeStore.added` (the ids added since the video was opened, live or by hand: `save()` pushes them too) still in the set shown (`lastAdded()`); a window blur drops the stroke held. `LiveView`: the Live switch, the band growing on the timeline while a key is held. `live.js` imports nothing, so `node tests/test_live.mjs` loads it |
| `web/js/common.js`, `style.css` | shared by the pages: the server status line, `CONFIG` (`GET /api/config`, fetched once, top-level `await`), the shared `api` client, stroke types, date format, `token()` (a CSS colour); one stylesheet |
| `api/main.py` | FastAPI app (`ricardovsky.api.main:app`, built by `create_app()`): serves the pages and health/info, includes the resource routers; maps the domain errors to 404/409/413/422/507 in one handler; sends `Cache-Control: no-cache` on the pages and `/static/*`, so a deploy reaches the browser on the next load; `GET /api/config`; on startup checks the settings, migrates the DB and deletes `.upload-*.part` left by a restart mid-upload. No SQL here |
| `api/services.py` | the API's rules, one service per resource, no HTTP: `VideoService` (the library scan, metadata, the files), `UploadService` (name and size checks, the streamed `.part`, link and probe), `StrokeService`, `CourtService` (re-fit through the pinned points, reset, the net per shot, the player's court track and movement stats), `JobService` (the objects step needs a pose file or a Body pose before it, every step of several videos at once, the worker's heartbeat age); built once by `App.api`. A broken rule raises a domain error |
| `api/videos.py` | `/api/videos*`: the routes and their bodies, each one call to `VideoService` / `UploadService` |
| `api/strokes.py` | `/api/videos/{id}/stroke-sets`, `/api/stroke-sets/{id}[/strokes]`, `/api/stroke-sets/{id}/motion`, `/api/strokes/{id}`: the routes and their bodies, each one call to `StrokeService` |
| `api/court.py` | `/api/videos/{id}/court`, `/api/videos/{id}/court-track`, `/api/stroke-sets/{id}/movement`, `/api/court-shots/{id}[/reset]`: the routes and their bodies, each one call to `CourtService` |
| `api/jobs.py` | `/api/videos/{id}/jobs`, `/api/jobs`, `/api/jobs/cancel`, `/api/jobs/{id}/cancel`: the routes and their bodies, each one call to `JobService` |
| `app.py` | the composition root (TLD-0015): `App.get()`, once per process, builds the `DataDir` from the `[paths]` settings (`data`, and `videos`: `data/` unless set, [TLD-0020](tld/0020-videos-folder.md)), the `Database` on its `ricardovsky.db`, and gives the `Settings`; the API and the worker take them from it |
| `storage/database.py` | `Database(path)`: `connect()` (foreign keys on, WAL, 5 s busy timeout; or read-only), `session()` (one connection and transaction, yields the repositories; `IntegrityError` → `Invalid`), forward-only `migrate()` keyed by `PRAGMA user_version`; stdlib only |
| `storage/repos.py` | all the SQL: `VideoRepo`, `StrokeRepo`, `CourtRepo`, `JobRepo`, `LabelRepo` over one session's connection, rows as dicts with their JSON parsed, `NotFound` for a missing row |
| `storage/data_dir.py` | `DataDir(root, videos)`: the `data/` layout and the videos folder (`data/` itself unless `[paths] videos` names another, [TLD-0020](tld/0020-videos-folder.md)): `video_path()` and uploads in the videos folder, `pose_path()` (`poses/<filename>.json`), `objects_path()` (`objects/<filename>.json`), `models`, the heartbeat file, `inside()` (a DB name never leaves its folder), upload and half-written files; `write_atomic()` (`.part` + `os.replace`); stdlib only |
| `config.py` | settings ([TLD-0008](tld/0008-application-configuration.md)): code defaults < `ricardovsky.toml` < `RICARDOVSKY_<SECTION>_<KEY>`, checked, read once per process (`load()` → typed `Settings`: `upload`, `ui`, `worker`, `pose`); `[pose]` passes through to the engine's `PoseParams`; stdlib only |
| `storage/migrations/schema.sql`, `schema-2-jobs.sql` … `schema-12-stroke-reviews.sql` | migration steps 1 (players, videos, strokes), 2 (jobs), 3 (stroke types for TLD-0010: the slices and `unknown`, a table rebuild), 4 (stroke sets for TLD-0012: each video's strokes move into a `Manual` set, `strokes` and `jobs` rebuilt) 5 (`court_shots` for TLD-0014, `jobs` rebuilt for the `court` step) 6 (`jobs` rebuilt for the `objects` step, TLD-0011) 7 (`videos.picks`, the picked players, [TLD-0023](tld/0023-pick-the-player.md)) 8 (`labels`, the training data, [TLD-0026](tld/0026-training-data-page.md)), 9 (`videos.camera`: behind, court or side, set in Details; `make train-strokes ARGS="--test-camera side"` holds out a view) and 10 (`videos.player_person`: 0 or 1, which of the pose file's people is the player, [TLD-0035](tld/0035-one-person-across-changeovers.md)), 11 (recording metadata, stroke feedback), 12 (`stroke_reviews`, [TLD-0039](tld/0039-stroke-review-queue.md)): tables, `CHECK` constraints, indexes |
| `domain/court.py` | the court model: ITF dimensions in metres (origin at the centre of the net, y towards the far baseline), the 14 keypoints in their stored order, the 9 painted lines; stdlib only |
| `domain/geometry.py` | `Court` (the 14 keypoints in pixels: `homography()`, `through(pinned)` re-fits around the owner's points, `default()`, `metres(points, height, size)` back to the court, from the ground or a plane `height` m up through the camera), `Camera.from_homography()` (focal length by Zhang's constraints), `Camera.plane(z)` (the homography of a plane z m up), `Net.drawing()` (ground line, posts, tape); [TLD-0021](tld/0021-court-follows-the-camera.md): `glides(shots)` (neighbouring shots whose courts differ by under 10 % of the court's width are one camera move), `follow(shots)` (every frame's court: gliding from shot middle to shot middle across a move, held elsewhere; runs of gliding shots, a new run being a cut) and `courts(shots)` ({frame: keypoints}); `framing(fits, height)`, the camera check's verdict from a few fitted frames ([TLD-0025](tld/0025-capture-guide.md)): `no_court` (half of them or more without a court), `cut_off` (the near baseline below the picture), `low` (the court under `LOW` = 20 % of the picture's height), else `ok` |
| `domain/movement.py` | [TLD-0017](tld/0017-player-on-court.md): `on_court(shots)` (a batched pixels → metres function through `follow()`, for the pose step's stitcher, [TLD-0019](tld/0019-near-player-by-court.md)); `ankles(pose, shots)`, each ankle in court metres per pose frame, placed 8 cm up (`ANKLE_H`) through the camera of its frame's court (across a camera move, mapped through both shots' courts and mixed, TLD-0021), on the ground where it gives no camera (#39); NaN without a court or that ankle; and each frame's run of shots; `court_track()` their midpoint, `None` where unseen; `near_only(strokes, track, fps)` drops the strokes whose contact is on the far half (`y > 0`: the far player, #18), used by `StrokesStep` and `eval-strokes`. [TLD-0018](tld/0018-movement-stats.md): `speed()` (0.2 s window, none across a cut (a new run of shots) or over 7 m/s), `video_stats()` (seconds, distance, top speed as the 99th percentile, foot moves, seconds per near-half zone), `stroke_stats()` (contact position, `stance()` angle and band, base width, moved and top speed from start to contact, `split_step()` the hips' dip before contact; `split_width()` the feet apart at its landing, the median over a frame or two either side: court metres where the court places both ankles, and the ankles' distance over the hip joints' in the picture, which needs no court). numpy only, computed on request, never stored |
| `domain/motion.py` | [TLD-0029](tld/0029-motion-model.md): the motion model. `Motion(smooth, racket, hand, fps)`: the near player as a chain (pelvis, trunk, upper arm, forearm, racket), x mirrored for a left-hander and y up; per frame the angles (pelvis and trunk rotation as proxies: `arccos(width / widest)`, widths in torso lengths; their separation; the trunk's lean; the elbow's angle; the racket's angle (head tip to head base) and its lag to the forearm), smoothed and differentiated with a numpy Savitzky-Golay (`savgol()`, 0.1 s, per run of seen frames); `peak()` with sub-frame timing (a parabola through 3 samples). `stroke(s)`: contact (the label's, else the head's peak speed, else the racket wrist's), the phases from the racket's angular velocity (backswing, forward swing, finish), the chain's peak times from contact and whether they come proximal to distal, head speed in m/s (the head's length as the scale, `HEAD_M` 0.33 m), swing path, racket drop, lag, contact point and finish in racket lengths, and the chart's series. 2D: kinematics on the picture, computed on request, never stored |
| `domain/labelling.py` | [TLD-0026](tld/0026-training-data-page.md): `TASKS` (a task declares its objects: a box and N named points; `racket`'s are RacketVision's order, which `engines/racket/train.py` imports), `check()` (boxes and points inside the picture, the task's point count, `v` 1 or 2), `candidates()` (a video's frames still to label: not labelled or skipped, not within 1 s of a labelled one), `windows()` (mode strokes: 0.5 s around each stroke's contact, or its middle), `guess()` (the objects file's racket as a label). numpy only |
| `domain/errors.py` | `NotFound`, `Conflict`, `Invalid`: what can go wrong in a request, without HTTP |
| `registry.py` | the strategy registry (TLD-0015): `@register(kind, name)` on each implementation, `lookup()`; `Strategy`, the base of every algorithm, holds its `Params` (a frozen dataclass) |
| `worker/worker.py` | `Worker`: the job loop (claim the oldest queued job, run its step, progress about once a second, finish), Cancel (a progress write that touches no row stops the step), one worker per data dir (a `flock` on the heartbeat file), the heartbeat thread, recovery after a crash, the schema check, the GPU memory freed after each job |
| `worker/steps.py` | `Step` (`name`, `needs`, `run(filename, progress) -> summary`) and `PoseStep` (the pose file; with the video's court, nobody on the far half is the near player, and the far player is a second track), `StrokesStep` (a new auto stroke set, the strokes on the far half dropped), `CourtStep` (the court per shot, keeping the shots the owner edited), `ObjectsStep` (the ball track and its bounces through `courts()`, its flights split at cuts, not at a camera move, TLD-0021; and the near racket when its weights exist); each gets its algorithms from `App.steps()` |
| `worker/cli.py` | `python -m ricardovsky.worker` (`__main__.py`): the worker; `pose VIDEO` (the pose pipeline once on a file, no DB), `eval-strokes [--spotter]`, `train-strokes [--test]`, `dataset-racket`, `train-racket` and `train-ball` (refused while a job runs), `eval-ball [--weights]`, `eval-racket [--tracker]` (each scores the implementation it names, so alternatives can be compared), `service` (the systemd user unit, TLD-0013). A bad engine name or parameter stops it at start |
| `worker/kaggle.py`, `kaggle/train_racket.py` | [TLD-0044](tld/0044-kaggle-run.md): `make kaggle-train` exports our racket labels, uploads them as a new private Kaggle dataset and starts the script as a notebook, inside the GPU quota left; `make kaggle-status` follows it, then downloads and checks the weights. Through the `kaggle` command line tool, never in CI |
| `engines/catalog.py` | imports every implementation so it registers; torch and ultralytics load only when a model runs |
| `engines/*/base.py` | the abstract bases, each naming the ticket of its next implementation: `PoseEstimator`, `PlayerStitcher`, `Smoother`; `CourtDetector`; `BallDetector`, `CandidatePicker`, `FlightTracker`, `EventClassifier`; `RacketDetector`, `NearRacketSelector`; `StrokeSpotter` |
| `engines/pose/params.py` | `PoseParams`: the pose run's settings, defaults and range checks (stdlib only), shared by the three pose stages |
| `engines/pose/pipeline.py` | `PosePipeline(estimator, stitcher, smoother).run(video, progress)`: probe → track → stitch → smooth → contract, and the `params` record; called by the pose step and `make pose`. No DB, no `data/` layout |
| `engines/pose/yolo.py` | `YoloPoseEstimator` (`yolo`): YOLO pose + BoT-SORT per frame, progress callback; ultralytics imported when it runs |
| `engines/between.py` | the frames the `baseline` pipeline skips in a fast video ([TLD-0040](tld/0040-every-second-frame.md)): `stride()`, `between()` the straight line between two measurements, `same_person()` and `same_racket()` when not to join them |
| `engines/pose/baseline.py` | the `baseline` pipeline's pose: `FrameEstimator` (detections without identities), and who the player is in them when nobody was picked, `[pose] automatic`: `FollowPlayer` (`follow`, default, [TLD-0042](tld/0042-follow-one-player.md)) or `FrameSelection` (`frame`, the largest in each frame) |
| `engines/pose/stitch.py`, `smooth.py` | `LargestStitcher` (`largest`, default) chooses the largest box per sample per court half. Explicit picks use the same continuity logic as `HeightStitcher`. `HeightStitcher` (`height`): near-player identity across id switches and cuts (seed, follow forwards and backwards, re-seed after a cut; with a court, ids whose feet stand on the far half are skipped, [TLD-0019](tld/0019-near-player-by-court.md); with picks, the stitcher reserves every picked track before extending any of them. Continuations must have comparable player heights. Sustained tracks that overlap at opposite ends can span a crossfade up to twice `max_overlap_s`, [TLD-0023](tld/0023-pick-the-player.md); `half="far"` stitches the far player the same way among the far-half ids only, [TLD-0022](tld/0022-both-players.md)); `SavitzkyGolaySmoother` (`savitzky_golay`): gap fill + Savitzky-Golay per joint, never across a cut |
| `engines/strokes/rules.py`, `evaluate.py` | `RuleStrokeSpotter` (`rules`), stroke spotting stage 1 ([TLD-0010](tld/0010-automatic-stroke-classification.md)): contacts at wrist-speed peaks, `classify()` the class by rules, `split_step()`/`serve_start()` the start, `follow_through()` the end; `StrokeEvaluator`: scoring against the labels (one-to-one contact matching, per-class F1, confusion matrix, start/end error, and for live labels without a contact the predicted contact inside the label, [TLD-0030](tld/0030-live-stroke-labelling.md)) into a markdown report. `make eval-strokes` reads the labels read-only: per video, the best stroke set if it is manual, else the newest manual one |
| `engines/strokes/fusion.py` | `FusionStrokeSpotter` (`fusion`, [TLD-0016](tld/0016-strokes-v2-fusion.md)): the rules' candidates, start and end, plus the objects file: contact where the ball's flight in and its flight out meet near the racket (every split within `search_s` of the wrist peak, a quadratic each side within `fit_tol`, a turn at `ball_speed` or faster, between frames), forehand or backhand from the ball's side of the hips, slice or topspin from the racket head's path (detected heads only, unless `filled_racket`); each falls back to the rule where its track is missing. `detect(pose, hand, objects)`; `contact_from` says which (`ball` or `wrist`) |
| `engines/strokes/learned.py`, `train.py` | `LearnedStrokeSpotter` (`learned`, the default, fusion until a model is promoted, [TLD-0031](tld/0031-learned-stroke-spotter.md)): `features()` the near player's pose at 25 fps, centred on the hips and in torso lengths, mirrored for a left-hander, a seen flag and the motion per joint (85 per frame); `network()` a temporal convolution net (dilations 1–16, 2.5 s receptive field, fully convolutional, a class per frame: none or a stroke type); `runs()` the runs where P(none) < `threshold` for `min_run_s`, typed by the mean probabilities; the contact inside each is fusion's. `train.py`: `example()` one video's labelled stretch (± 2 s), `targets()` blind to 3 frames at every label edge, `train()` Adam over random 256-frame crops with inverse-frequency class weights, `frame_scores()`. `make train-strokes [--test VIDEO]` writes `data/models/strokes-tcn.pt` and its `.json` (videos, steps, commit, scores), and scores a held-out video with `learned`, `hybrid` and `fusion`. `HybridStrokeSpotter` (`hybrid`, [TLD-0033](tld/0033-hybrid-stroke-spotter.md)): fusion's strokes, each typed by the net's mean probabilities from its start to its end; `type_from` says `net`, or `rules` when there are no weights. `models`: the data folder's `models/`, set by `app.py` |
| `engines/court/line_fit.py` | `LineFitCourtDetector` (`line_fit`), court geometry ([TLD-0014](tld/0014-court-geometry.md)): shots, each a stretch where the camera holds still, with the court's 14 keypoints or none. Its stages: `LineMask` (white-line mask) → `LineExtractor` (Hough lines merged, first from the mask's blobs at least 2 % of the width long, so a crowd's seats and text don't make false lines; then from the whole mask when that finds no court; two directions, a line 10 to 25° from the strongest in both, `apart`) → `HypothesisGenerator` (every line pair matched to the model; only courts that a camera standing off the court could see, `camera`) → `CourtScorer` (Farin scoring) → `CourtRefiner` (each line re-fitted to its pixels; `HuberRefiner` is the fast one, `fast = false` the slow way everywhere); `ShotTracker`: keyframes every 0.1 s, the previous court followed, while there is none a full search at most 0.5 s apart (`search_every_s`; the court it finds is followed back), a cut or a court that moved 0.5 % of the width from the shot's first keyframe starts a shot (so a slow pan can't drift); `sample(video, n)`: n frames spread over the video, each fitted from scratch (the camera check). OpenCV + numpy, no weights; the app builds it too, so the engine catalog imports scipy, torch and ultralytics only inside the code that runs a model |
| `engines/racket/body.py`, `body_gaps.py` | Offline full-body fit ([design](algorithms/motion-reconstruction.md#full-body-model)): pelvis, trunk, arms, legs and racket in one robust solve per shot, and its hidden-joint benchmark (`make benchmark-body`). Production does not use it |
| `engines/ball/tracknet.py`, `tracknet_model.py` | `TrackNetV3Detector` (`tracknet_v3`), ball detection ([TLD-0011](tld/0011-ball-and-racket-tracking.md)): TrackNetV3 as trained by RacketVision (MIT), a U-Net over a median background (`Background`) + the last 4 frames at 512×288 → a heatmap, up to 3 blobs above 0.5 per frame. `tracknet_model.fetch()` downloads the pinned checkpoint, checks its SHA-256 and keeps only its tensors (read with torch's weights-only loader, the training log's classes bound to inert stubs). `[ball] weights` names another weights file, of any width |
| `engines/ball/train.py`, `evaluate.py` | [TLD-0045](tld/0045-small-ball-net.md): `make train-ball` trains a narrower TrackNetV3 on RacketVision's labelled frames and today's network's heatmaps, the best epoch by validation F1; `kaggle/train_ball.py` runs the same module on Kaggle. `make eval-ball` scores a weights file on the 43 test clips and times it |
| `engines/ball/track.py` | ball clean-up, numpy: `BallTrack.play` (the rallies: the ball seen within `play_gap_s` of itself, at least `play_min_s`, padded by `play_before_s` and `play_after_s`, [TLD-0024](tld/0024-trim-dead-time.md)), `NearestPicker` (`nearest`: fixed spots dropped, the candidate nearest the track kept; "fixed": in one place in `static_share` of the frames around it, on the court where the frame has one, `still_m`, so a ball lying on the court or a mark on it stays fixed while the camera pans, though the detector sees it only now and then), `QuadraticFlightTracker` (`quadratic`: chained at a ball's speed, never across a cut, cut into flights where one quadratic in time stops fitting, a lone point off its flight dropped), `CourtEventClassifier` (`court`: where two flights meet, a hit in the player's reach, a bounce on the court, else by the screen); `BallTrack` puts them together and fills gaps up to 0.2 s from the fit |
| `engines/racket/yolo.py` | `YoloRacketDetector` (`yolo`): the fine-tuned YOLO26-pose on every frame (box + 5 keypoints: top, bottom, handle, left, right); `WristSelector` (`wrist`): the racket whose handle is nearest the racket-hand wrist (either wrist when the hand is unknown), within one forearm, using 35% of the torso length as a lower bound for foreshortened arms ([TLD-0011](tld/0011-ball-and-racket-tracking.md)) |
| `engines/racket/track.py`, `evaluate.py` | The racket tracker ([TLD-0028](tld/0028-racket-tracking.md)), `[racket] tracker`. Each tracker anchors the handle to the near player's smoothed dominant wrist after fitting. The player's hand setting takes precedence. Without it, detections vote for one wrist across the clip. When the wrist is briefly occluded, the held tracker interpolates its position relative to the visible elbow for up to 0.8 s. Longer gaps with no wrist evidence end the projection. `HeldRacketTracker` (`held`, the default) treats the racket as a body held in the racket hand. Over each stretch between cuts and id switches it fits, in both directions at once: the axis from the head's bottom to its top, as an angle to the forearm (unwrapped along the detections); its apparent length; and every point's place in the racket's frame. Each is a smoothing spline, and a stiffer fit first finds the wrong detections. Frames between two detections at most `max_gap_s` apart are filled (`tracked: true`, drawn dashed). For longer gaps in a moving arm track, the held tracker projects the racket from the wrist and the nearest reliable shaft angles. It requires at least three detections in the same continuous arm track. This covers up to `carry_s` seconds between observations and at most 0.75 s beyond them. Cuts and player switches split the track. These display estimates (`inferred: true`, dotted) are excluded from training suggestions and swing measurements. A lone detection off the fit by more than `reject` is replaced; a run of them 0.3 s or longer is a handover and stays as seen. `interp` fills straight lines between detections; `none` keeps the selector's choice. `evaluate.py`, for `make eval-racket`: the detector and the pose on RacketVision's 43 test clips, cached once in `data/eval/racketvision/`, then PCK@0.1 of the per-frame choice, the tracker, and its fill with the labelled frames' detections hidden |
| `engines/racket/train.py` | `RacketTrainer`, for `make train-racket`: RacketVision's tennis labels and clips downloaded at a pinned revision (`fetch()`, what is missing only), its racket-labelled frames decoded to a YOLO pose set in `data/datasets/racket-yolo/` (1280 px wide; 10 % of the train clips held out for validation), YOLO26s-pose fine-tuned at 960 px (8 h cap on the GTX 1060), `pck()` PCK@0.1 on a test split of any YOLO pose set. [TLD-0027](tld/0027-own-racket-dataset.md): `RacketExport` writes the owner's labels (the `labels` table's done frames) to `data/datasets/racket-own/`, split by video (`[labelling] racket_test`, else a stable hash: ~20 % test, ~10 % of the rest val), frames decoded as the Training data page showed them, a null point `0 0 0`, a frame with nothing in it an empty label file, and a `manifest.json` (counts per split and video, a hash of the labels). `both_yaml()` trains on RacketVision's set and ours at once; `better()` keeps a new model only if it beats the current one on our test set (from `[labelling] min_test_rackets` rackets, else on RacketVision's); `promote()` moves the current weights to `.prev.pt` / `.prev.json` and writes the new ones with their record (datasets, commit, training settings, metrics per test set). `kaggle/train_racket.py` runs the same fine-tune on a Kaggle GPU from the zip `make kaggle-racket` builds; `train-racket --weights` then scores and promotes it here |
| `engines/pose/contract.py` | contract v1: `VERSION`, `NAMES`, `SKELETON`, `contract()` |
| `engines/pose/render.py` | debug video with the skeleton burned in (`--render`) |
| `tests/test_strokes.py` | stroke spotting on synthetic keypoint tracks: contact frame, forehand vs two-handed backhand, slice, serve and toss start, split-step start, mirroring, no stroke across a cut, the report's numbers |
| `tests/test_court.py` | court geometry on synthetic frames: the court found within 3 px under distractors (net tape, an ad board, a player), none on a frame without one, shots split by a pan and by a cut |
| `tests/test_objects.py` | ball clean-up on synthetic throws: a false detection dropped, an occlusion filled, the bounce found; no fill across a cut; a near-player hit is not a bounce; a bounce in metres through a known homography; the near racket (nearest the right wrist, none beyond a forearm); the held racket filled along a 150° swing it missed, a wrong detection replaced, a handover kept, no fill past 0.3 s; the YOLO pose label format |
| `tests/test_config.py` | settings: layering, every error message, the example file naming every key (stdlib) |
| `tests/test_api.py` / `test_pose.py` / `test_worker.py` | API tests on a temporary `data/` / stitching, smoothing, JSON contract on synthetic tracks and the engines import rule / the worker's claim, recovery, cancel and atomic write with fake steps (no GPU). Run from the repo root: `python -m tests.<name>` |
| `requirements-app.txt`, `requirements-engine.txt` | pins of the app image (`.venv-app`) / of the host `.venv` (plus torch cu126) |
| `Dockerfile`, `compose.yaml`, `compose.dev.yaml`, `Makefile` | image, run config (`make` reads `[server] port` and `[paths]` through `config.py` and passes them to compose on its command line; the data dir mounted at `/srv/data`, the videos folder at `/srv/videos`, `ricardovsky.toml` mounted read-only), dev override, commands |
| `ricardovsky.example.toml` | every setting with its default, the port and folders included; the real file is gitignored |
| `.github/workflows/ci.yml` | CI on every PR, image publish on `main` |

## Pipeline

Pose extraction runs on the host, in `.venv` (torch CUDA 12.6 build, GPU), never in the app container ([TLD-0006](tld/0006-body-skeleton-overlay.md)). It starts from the browser (Run on the Pipeline panel; the worker service runs the job) or by hand; both call `engines/pose/pipeline.run()` with the same defaults and write the same file:

```bash
make deploy                     # the app, then the worker service that runs the jobs queued from the web app
make pose VIDEO=data/clip.mp4   # -> data/poses/clip.mp4.json; prints frame count, id switches, coverage per joint
```

`PosePipeline.run()` runs in five steps (track, stitch, smooth, who is who, contract; each stage the implementation `[pose]` names):

1. **Detect and track** (`detect.py`). YOLO26m-pose (COCO-17 keypoints) plus BoT-SORT (`botsort.yaml`) on every k-th frame, which gives boxes and keypoints per tracker id. k = round(fps / `max_fps`) (30 by default, so 2 for a 60 fps video, 1 for 30 or 25; `max_fps = 0` is every frame); the stitch runs on those samples at fps / k, and its result is spread back to the frames, NaN between samples, which the smoother fills ([TLD-0034](tld/0034-pose-stride.md)).
2. **Stitch the near player** (`stitch.py`). The default `largest` strategy compares box area at each sampled frame among tracks eligible for that half. Equal areas favour the previous track. An explicit pick uses the existing pick-based stitching logic. The optional `height` strategy seeds with the id that has the biggest summed box area. When that id ends, continue with the first id that starts within 0.5 s and whose box centre is within one box-width of the last box. The same rule runs backwards from the seed's first frame. Anything else is left as a gap, because a gap is better than a jump to another person. Edited footage cuts between camera shots and the player reappears elsewhere, so when a chain stops, the biggest unused id that shares no frame with the chosen ones, lasts at least 1 s and is at least half the first seed's height starts a new chain (the far player and ball kids are much smaller). The frames where the id changed, both same-shot bridges and new chains after a cut, are listed in `id_switches`. With the video's court (the pose step reads it once Court has run), an id whose feet (the box's bottom centre) stand on the far half in most of its frames is never seeded or chained, so a close-up of the far player after a cut is not followed ([TLD-0019](tld/0019-near-player-by-court.md), #18). With the court and `[pose] players = "both"` (the default), the same stitch runs a second time among the ids on the far half only, which gives the far player ([TLD-0022](tld/0022-both-players.md)); it is smoothed the same way, between its own `id_switches`. `players = "near"` skips it.
3. **Smooth** (`smooth.py`). Points below `conf` are dropped, gaps up to `max_gap_s` are filled linearly, and each contiguous run gets a Savitzky-Golay filter (`window_s`, `polyorder`). The filter is zero-lag, and longer gaps stay gaps. Each segment between two `id_switches` is smoothed on its own, so nothing is interpolated or blended across a camera cut.
4. **Who is who** (`people.py`, [TLD-0035](tld/0035-one-person-across-changeovers.md), only when both players are tracked). Each track's segments (its seen frames between `id_switches`) get a look: the shirt's (shoulders to hips) and the shorts' (hips to knees) HSV histograms on up to 6 frames. A near and a far segment that overlap in time are linked, being two people, and each linked group is sorted into person 0 and 1 by the closer mean looks, repeated until stable. Person 0 is the first near segment's. Players change ends every odd game, so the near track is not always the same person.
5. **Write** (`contract.py`). The output is the keypoints file below; `python -m ricardovsky.worker pose VIDEO --render out.mp4` (`render.py`) also burns the skeleton into a video for debugging.

**File contract v1** (`data/poses/<video filename>.json`, local only like the rest of `data/`):

| Key | Value |
|---|---|
| `version` | `1` |
| `video`, `fps`, `frames`, `width`, `height` | source file name and its decoder properties; `frames` = decoded frame count |
| `keypoints`, `skeleton` | the 17 COCO names, and the joint index pairs to draw |
| `params` | `model`, `ultralytics`, `tracker`, `conf`, `max_gap_s`, `window_s`, `polyorder`, the stitch thresholds `max_wait_s`, `min_height`, `min_seed_s`, `max_overlap_s`, `players` (TLD-0008, TLD-0022), `picks_missed` (the selections that are on nobody, per half; when all are, or nobody is found, the run fails and the earlier file stays), `commit`: everything needed to reproduce the run |
| `id_switches` | frames where the stitched player changes tracker id |
| `raw` | per frame, 17 × `[x, y, conf]` or `null` (not seen, or below `conf`) |
| `smooth` | per frame, 17 × `[x, y]` or `null` |
| `far` | the far player ([TLD-0022](tld/0022-both-players.md)): `{id_switches, raw, smooth}` as above, or `null` (not tracked, or no court). Added to v1: the other keys are unchanged, and `raw`/`smooth` stay the near player's |
| `people` | on the near track and on `far`, when both are tracked ([TLD-0035](tld/0035-one-person-across-changeovers.md)): `[[first_frame, last_frame, person]]`, one per segment, person 0 or 1, the same person across both tracks. Added to v1 |

Points are in source pixels (x right, y down, origin top-left). Frame `i` is shown from `i/fps` to `(i+1)/fps`.

### Worker

The worker (`worker/worker.py`, [TLD-0007](tld/0007-video-pipeline-runs.md)) is a single foreground process. Its states and moves:

```mermaid
stateDiagram-v2
    [*] --> queued: Run (POST jobs)
    queued --> running: worker claims, oldest first
    queued --> cancelled: Cancel, or a step it reads ended without a result
    running --> cancelling: Cancel
    cancelling --> cancelled: next progress write touches no row, or found at startup
    running --> done: result renamed into place
    running --> failed: exception, worker stopped (Ctrl-C) or worker restarted (crash)
```

- **Start:** it refuses to run when the DB's `user_version` is older than `SCHEMA_VERSION` (5; the app owns migrations: start it once), or when another worker holds the `flock` on `data/.worker` (a second worker's recovery would fail the first one's job; the kernel drops the lock on a crash). Then it recovers: `running` → `failed` "worker restarted", `cancelling` → `cancelled`.
- **Claim:** one `UPDATE jobs SET status = 'running' … WHERE id = (SELECT … WHERE status = 'queued' ORDER BY id LIMIT 1) RETURNING …`, so a job is claimed once even if the app writes at the same moment. Idle: sleep 1 s.
- **Progress:** `detect()` calls back after every frame; the worker writes `UPDATE jobs SET progress = ? WHERE id = ? AND status = 'running'` at most once a second, and always at 1 just before the result is renamed in. When that write touches no row, the job was cancelled: the step stops, the `.part` file is deleted, any previous pose file stays, and the job becomes `cancelled`. Cancel latency is under a second on the GTX 1060.
- **Result:** `data/poses/<file>.json.part`, then `os.replace`, so the page never reads half a file. `done` carries a summary ("1341/1741 frames, 3 id switches"); a cancel that lands after the last write is too late, and the job ends `done`.
- **A step without a result** (failed or cancelled) cancels the steps queued after it on that video that read it: Ball and racket and Strokes after Body pose, Strokes after Ball and racket. They would run on the file of an earlier run ([TLD-0043](tld/0043-run-all-steps.md)).
- **Heartbeat:** a thread touches `data/.worker` every 2 s, even while a step holds the main thread; the API reports `worker_online` while the file is less than 10 s old. Ctrl-C and SIGTERM mark the running job `failed` "worker stopped" and remove the file.
- **Steps:** `App.steps()` builds `PoseStep`, `CourtStep`, `StrokesStep` and `ObjectsStep` (`worker/steps.py`) with the algorithms the settings name; a new step (feet) is one `Step` subclass (`name`, `run(filename, progress) -> summary`) plus a value in the `unknown_step` `CHECK`. After each job the worker frees torch's cached GPU memory (an idle worker held 4.8 of the 6 GB).

## API

Copied from [TLD-0002](tld/0002-video-database.md) and [TLD-0007](tld/0007-video-pipeline-runs.md); keep them in sync. Also: `GET /` (Home), `GET /label` (Labelling), `/static/*`, `GET /api/health`, `GET /api/info`, `GET /api/config` (`{ui, upload: {max_mb, extensions}}`, an allowlist of the settings).

| Method | Path | Body / result |
|---|---|---|
| GET | `/api/videos` | `[{id, filename, exists, player, hand, played_on, tournament, fps, duration_s, width, height, best_set_id, stroke_count, has_pose, has_objects, has_court}]`; `stroke_count` counts the best stroke set (`best_set_id`, `null` when none); `has_pose` is true when `data/poses/<filename>.json` exists, whether from a pipeline run or `make pose` |
| PATCH | `/api/videos/{id}` | `{player?, hand?, played_on?, tournament?, camera?, player_person?}` (`player_person`: 0, 1 or null, TLD-0035). The player is matched by name and created if new. |
| PUT | `/api/videos/{id}/picks` | `{near: [[frame, x, y]], far: [...]}` in source pixels, the whole set replaced ([TLD-0023](tld/0023-pick-the-player.md), #49); each click inside the video's frames and picture, else `422`. The video comes back with them, and every video carries `picks`. |
| GET | `/api/videos/{id}/file` | the video bytes; Range requests are supported so the browser can seek |
| PUT | `/api/videos/upload/{filename}` | raw body (the file's bytes, no multipart) → `201` and the probed video row. `422` unless a plain name ending in one of `[upload] extensions` (also an unreadable file), `409` if the name exists, `413` above `[upload] max_mb` |
| GET | `/api/videos/{id}/pose` | `data/poses/<filename>.json` (contract v1); `404` with the `make pose` hint when it is not there yet |
| GET | `/api/videos/{id}/objects` | `data/objects/<filename>.json` ([TLD-0011](tld/0011-ball-and-racket-tracking.md), contract v1: `{version, video, fps, frames, width, height, ball: [[x, y, conf] \| null], ball_fill: [frame], events: [{frame, kind: "bounce" \| "hit", court: [x_m, y_m] \| null}], play: [[start_s, end_s]] (the rallies, [TLD-0024](tld/0024-trim-dead-time.md); missing in files from before it), racket: [{box: [cx, cy, w, h], kp: [[x, y, conf] x 5], tracked, inferred?, wrist?, handle_estimate?, box_estimate?} \| null] \| null, params}`; `conf` is `null` on a filled frame; `racket` is `null` until `make train-racket` made its weights). When `wrist` is present (9 left, 10 right), `kp[2]` uses that wrist's coordinates. The Racket page uses `handle_estimate` and `box_estimate` to suggest the physical racket for training. `404` until the step ran |
| POST | `/api/videos/{id}/jobs` | `{step: "pose" \| "court" \| "objects" \| "strokes"}` → `201` and the job; `409` (`one_active_job`) while one is queued, running or cancelling, and for `objects` with neither a pose file nor a Body pose queued or running; `422` (`unknown_step`) |
| GET | `/api/videos/{id}/jobs` | `{worker_online, jobs: {step: job}}`, the latest job of each step. A job is `{id, video_id, step, status, progress, message, created_at, started_at, finished_at}` |
| POST | `/api/jobs/{id}/cancel` | queued → `cancelled`; running → `cancelling` (the worker stops it); `200` and the job, `409` once finished |
| GET | `/api/jobs` | `{worker_online, jobs: [{id, video_id, step, status, progress, filename, duration_s}], pace: {step: seconds of work per second of video}}`: what is queued or running, in the order it runs |
| POST | `/api/jobs` | `{video_ids, court}` → `201 {queued, skipped: [video id]}`: every step of each video, one video after the other; a video with an active job is skipped |
| POST | `/api/jobs/cancel` | every queued job → `cancelled`; `{cancelled}`: how many |
| GET | `/api/videos/{id}/stroke-sets` | `[{id, video_id, name, source, params, is_best, stroke_count, created_at}]`, newest first ([TLD-0012](tld/0012-stroke-sets.md)); `params` is the auto run's `StrokeParams`, `null` by hand |
| POST | `/api/videos/{id}/stroke-sets` | `{name, copy_from?}` → `201` and a new manual set, empty or a copy of another set of the video; it is the best when the video has none. `422` on a taken or blank name |
| PATCH / DELETE | `/api/stroke-sets/{id}` | `{name?, is_best?}` (`is_best: true` clears the video's old best in the same transaction) / `204`, its strokes go with it |
| GET | `/api/stroke-sets/{id}/strokes` | `[{id, type, start_s, end_s, contact_s, notes}]` ordered by `start_s` |
| POST | `/api/stroke-sets/{id}/strokes` | `{type, start_s, end_s, contact_s?, notes?}` → `201` and the stroke |
| PATCH / DELETE | `/api/strokes/{id}` | partial update / `204` |
| GET | `/api/videos/{id}/court` | `{points, lines, shots: [{id, start_frame, end_frame, auto, keypoints, pinned, score, edited, net}]}` ([TLD-0014](tld/0014-court-geometry.md)): the 14 point names and 9 lines of the court model, and the shots in frame order (`end_frame` exclusive; keypoints are 14 `[x, y]` in source pixels, `null` for no court; empty until the court step ran). `net` (#24): `{ground, posts, tape}` in source pixels, from the current keypoints: the division under the net across the doubles court, and through the shot's camera (focal length from the homography, principal point at the centre) the net's ends and its tape (1.07 m at the ends, 0.914 m at the centre); `posts` and `tape` are `null` when the court gives no camera, `net` is `null` without a court; PUT and reset return it too |
| GET | `/api/videos/{id}/framing` | `{verdict, message, found, frames}` ([TLD-0025](tld/0025-capture-guide.md), #50): the court fitted on 5 frames, what to change about the camera; a few seconds |
| GET | `/api/videos/{id}/court-track` | `{fps, track, points, lines, stats}` ([TLD-0017](tld/0017-player-on-court.md)): `track` is the near player's feet per pose frame, `[x, y]` court metres or `null` (no court in the shot, no ankles); `points` the court model's 14 keypoints in metres; `stats` ([TLD-0018](tld/0018-movement-stats.md)) `{seconds, distance_m, top_speed, steps, zones_s: {behind, middle, inside}}`; `404` without a pose file |
| GET | `/api/stroke-sets/{id}/movement` | `[{id, contact, stance, stance_deg, base_m, moved_m, top_speed, split_s, split_width_m, split_width_hips}]` per stroke of the set ([TLD-0018](tld/0018-movement-stats.md)): contact `[x, y]` court metres, stance `open` / `semi-open` / `neutral` / `closed` (forehands and backhands), each `null` when unseen; `split_s` seconds from the split step's landing to contact, `null` for a serve or none found; `split_width_m` the feet apart at that landing in metres (`null` without a court) and `split_width_hips` in hip widths (the hip joints' distance in the picture, so it works on any view); the Movement panel shows metres, else hip widths, and without a court it shows only the split steps; `404` for an unknown set or without a pose file |
| GET | `/api/stroke-sets/{id}/motion` | per stroke of the set ([TLD-0029](tld/0029-motion-model.md)): `{id, contact_s, phases {backswing, forward, contact, finish} s, head_speed, head_speed_peak (m/s, in the picture), swing_path_deg, drop, lag_forward_deg, lag_contact_deg, contact_point, finish ([out, up] racket lengths), sequence {pelvis, trunk, elbow, racket} peak s from contact, proximal_to_distal, series {t, pelvis, trunk, elbow, racket} deg/s}`, each `null` when unseen; the racket from the objects file when there is one; `404` for an unknown set or without a pose file |
| GET | `/api/review` | `{checked, cards: [{kind, video_id, filename, detected, label}], answered}`; kind `extra`, `missed`, `type` or `timing`. Final-test videos are left out ([TLD-0039](tld/0039-stroke-review-queue.md)) |
| POST | `/api/review/answers` | `{video_id, kind, detected, label, value}`: the label becomes `value` (null: none) and the answer is stored. `409` if the label changed since |
| DELETE | `/api/review/answers/{id}` | undo: the label's row as it was; `409` if it was edited since |
| GET | `/api/labelling/tasks` | `{task: {label, points, point_labels}}` ([TLD-0026](tld/0026-training-data-page.md)) |
| GET | `/api/videos/{id}/frames/{n}.jpg` | frame n decoded with OpenCV, JPEG quality 90, source pixels; `422` past the end, `404` for an unknown video or a missing file |
| GET | `/api/labelling/{task}/next?video=&mode=random\|strokes&pending_video=&pending_frame=` | a random frame still to label (as the route below); without `video`, the video drawn first, weighted towards the least labelled; `pending`: a frame shown but not saved, counted as labelled; `404` when none is left, `422` for an unknown task or mode |
| GET | `/api/labelling/{task}/{video}/{frame}` | `{video_id, filename, frame, fps, width, height, label, guess}`: the frame's label (`null` if none) and the model's guess (the objects file's racket, `[]` without) |
| PUT | `/api/labelling/{task}/{video}/{frame}` | `{status: done \| skipped, objects: [{box, points}], source: manual \| guess}` replaces the frame's label; `422` for a box or point outside the picture, a wrong point count, an unknown task, a frame past the end |
| GET | `/api/labelling/{task}/stats` | per video with labels: `{video_id, filename, done, empty, skipped, objects}` |
| PUT | `/api/court-shots/{id}` | `{keypoints: 14 [x, y] \| null, pinned?: [index]}`: the court re-fitted through the pinned points (exactly with 4 or more, else weighted 100× against the others) and stored with `edited`; `null` removes the court. `422` on a wrong count, an index out of 0–13, or points that make no court |
| POST | `/api/court-shots/{id}/reset` | back to the court step's fit (`edited` cleared); where it found none, a default court to drag into place |

## Data model

From `storage/migrations/schema.sql` (it wins on any disagreement). All tables are `STRICT`; times are seconds. Stored times are frame starts `i / fps`, so the frame is `round(t × fps)`; the player shows `floor(t × fps)` for any playback time (see [UI](#ui)).

```mermaid
erDiagram
    players ||--o{ videos : "plays in"
    videos  ||--o{ stroke_sets : "has"
    stroke_sets ||--o{ strokes : "contains"
    videos  ||--o{ stroke_reviews : "has"
    videos  ||--o{ jobs : "runs of"
    videos  ||--o{ court_shots : "has"
    videos  ||--o{ labels : "has"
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
        TEXT picks "JSON, NULL: nobody picked (TLD-0023)"
    }
    stroke_sets {
        INTEGER id PK
        INTEGER video_id FK "NOT NULL, ON DELETE CASCADE"
        TEXT name "NOT NULL, not blank, UNIQUE per video"
        TEXT source "manual | auto"
        TEXT params "JSON StrokeParams, iff auto"
        INTEGER is_best "0 | 1, at most one per video"
        TEXT created_at "UTC, default now"
    }
    strokes {
        INTEGER id PK
        INTEGER set_id FK "NOT NULL, ON DELETE CASCADE"
        TEXT type "serve | forehand | backhand | forehand_slice | backhand_slice | forehand_volley | backhand_volley | overhead | unknown"
        REAL start_s "NOT NULL"
        REAL end_s "NOT NULL, start_s < end_s"
        REAL contact_s "NULL, between start_s and end_s"
        REAL score "auto runs: wrist speed at contact; NULL by hand"
        TEXT notes
        TEXT created_at "UTC, default now"
    }
    court_shots {
        INTEGER id PK
        INTEGER video_id FK "NOT NULL, ON DELETE CASCADE"
        INTEGER start_frame "NOT NULL, >= 0, UNIQUE per video"
        INTEGER end_frame "NOT NULL, > start_frame, exclusive"
        TEXT auto "JSON 14 [x, y] from the court step, NULL: none found"
        TEXT keypoints "JSON 14 [x, y] shown and used, NULL: no court"
        TEXT pinned "JSON keypoint indices the owner placed"
        REAL score "NOT NULL, auto fit: share of its lines on line pixels"
        INTEGER edited "0 | 1, a re-run keeps edited shots"
    }
    jobs {
        INTEGER id PK
        INTEGER video_id FK "NOT NULL, ON DELETE CASCADE"
        TEXT step "pose | court | objects | strokes"
        TEXT status "queued | running | cancelling | done | failed | cancelled"
        REAL progress "0..1"
        TEXT message "summary when done, error when failed"
        TEXT created_at "UTC, default now"
        TEXT started_at "NULL until claimed"
        TEXT finished_at "NULL while active"
    }
    labels {
        INTEGER id PK
        TEXT task "NOT NULL, a key of domain/labelling.TASKS"
        INTEGER video_id FK "NOT NULL, ON DELETE CASCADE"
        INTEGER frame "NOT NULL, >= 0, UNIQUE per task and video"
        TEXT status "done | skipped"
        TEXT objects "JSON [{box [x0, y0, x1, y1], points [[x, y, v] | null]}], source pixels"
        TEXT source "manual | guess (the model's, accepted unchanged)"
        TEXT updated_at "UTC"
    }
```

Index `strokes_set_start (set_id, start_s)` serves "strokes of a set in time order". The partial unique index `one_best_set (video_id) WHERE is_best` allows one best stroke set per video (none after the best is deleted); the best set is the one Home counts and the Labelling page opens on. The partial unique index `one_active_job (video_id, step) WHERE status IN ('queued', 'running', 'cancelling')` allows one active run per video and step; finished jobs stay as the run history and are deleted with their video.

## UI

Three static pages, no framework, templating or build step ([TLD-0003](tld/0003-video-library-player.md), [TLD-0004](tld/0004-stroke-labeling.md), [TLD-0005](tld/0005-home-and-labelling-pages.md)). Desktop only (≥1280 px; checked at 1366×768 and 1920×1080). The pages share the nav bar (markup duplicated in the HTML files), `common.js` and `style.css`. The scripts are native ES modules in `web/js/` (`<script type="module">`, `import`/`export` between files, no bundler), one class per layer and panel ([TLD-0015](tld/0015-object-oriented-structure.md)): `home.js` and `label.js` only build the page's objects and hand each the ones it needs (the `Player`, the `StrokeStore`, the `Overlay`); no module imports an entry module.

```
/                 Home (index.html + js/home.js)
├── nav           Ricardovsky · Home · Labelling · Training data (aria-current="page" on the active one) · server status
├── intro         what the project does; pipeline record → label → track (soon) → analyse (soon)
├── totals        videos · labelled strokes · strokes per type (GET /api/videos, then the best stroke set of each labelled video)
├── upload        "Upload video" → file picker (.mp4 .webm .mov) → <progress> + % → opens /label?video=<new id>
├── run all       every step of the ticked videos, court first or not, what is replaced and a rough time; the queue, Cancel all queued
└── videos table  a box to tick · file · player · date dd/mm/yyyy · tournament · duration · strokes · pose · status; "Label" → /label?video=<id>
                  (missing files get a badge and no link; pose = latest pose job: — · queued · NN % · ✓ · failed · cancelled)

/label?video=<id> Labelling (label.html + js/label.js)
├── nav           same, "Labelling" active, plus the video switcher <select> (changes ?video= with pushState)
└── main.layout   [viewer | strokes]
    ├── viewer    <video> (max-height keeps controls + timeline on screen at 1366×768), controls, timeline with stroke bars;
    │             #overlay over the picture: current stroke badge + "● CONTACT", court canvas, skeleton canvas, ball canvas + legend;
    │             checkboxes Overlay · Skeleton · Raw points · Court · Ball (kept in localStorage); pose hint/warning under the timeline;
    │             the court line ("Court · shot 3 of 12 (frames …) · automatic, fit 91 %") with Edit court · Place court ·
    │             Reset to auto · Remove court; while editing the court canvas takes the pointer and the video pauses
    ├── strokes   right column, sticky beside the video, two collapsible <details> panes whose bodies resize
    │             (drag the corner; open state and height kept in localStorage; the column scrolls if they don't fit):
    │             · Stroke set and marks: stroke set <select> (★ best, count, auto) with New · Copy · Rename ·
    │               Set as best · Delete, Compare with <select> + its numbers; type picker, Start/Contact/End marks, Save/Cancel
    │             · the save/delete message, between the panes (seen when one is collapsed)
    │             · Strokes in this set (N): the list, newest first (by id)
    └── below     under the video, side by side:
        ├── pipeline  Run all steps and the queue, then steps 1 Video · 2 Body pose (Run / progress / Cancel) · 3 Court (same) · 4 Racket (disabled) · 5 Strokes (Add analysis / Cancel)
        └── details   form (collapsed once the video has a player;
                      date typed and shown as dd/mm/yyyy, converted to/from ISO only in the browser)
```

- **Selection:** the video is `?video=<id>`, so a link from Home, a reload and Back/Forward (`popstate`) all land on it. `/label` with no id shows the switcher and "Pick a video". Old `/#video=<id>` links (before TLD-0005) reach Home, which forwards them to `/label?video=<id>` with `location.replace`.

- **Frames:** frame `i` covers `[i/fps, (i+1)/fps)`; the clock shows `floor(t × fps)`. Frame steps, jumps to a mark and clicks on a stroke seek to the frame's **midpoint** `(i + 0.5) / fps`, because a seek to the exact boundary can show the previous frame. Pausing (`Space`, Play, click) also seeks to the midpoint of the frame on screen (rVFC's), because after a pause `currentTime` can sit one frame before or after the picture. Marks store the frame start `i / fps`.
- **Overlay:** `#overlay` is sized to the picture inside `<video>` (`ResizeObserver`), ignores the pointer and is `aria-hidden`. It is keyed to the frame on screen: `requestVideoFrameCallback`'s `mediaTime` (rounded to a frame index), plus `seeked`. The stroke badge covers start to end frame; `● CONTACT` lasts 0.2 s from the contact frame.
- **Skeleton** ([TLD-0006](tld/0006-body-skeleton-overlay.md)): a `<canvas>` in `#overlay`, its pixels sized to the picture × `devicePixelRatio`. Each presented frame draws `smooth[i]` from the pose file, scaled from source pixels by one factor per axis. Every tracked joint also gets a dot, so you can see exactly which points the model found. A `null` joint draws nothing. Left side blue, right side orange and dashed (not colour alone), head white, each over a dark outline; "Raw points" adds the unsmoothed detections as green dots. Switching video clears the canvas before the new file loads. A pose file whose frame count or fps disagrees with the video (by more than one frame) gets a warning and is still drawn.
- **Upload** ([TLD-0007](tld/0007-video-pipeline-runs.md)): the file goes as the raw body of an `XMLHttpRequest` `PUT` (not `fetch`, which has no upload progress), so the bar shows real bytes sent. A file over `[upload] max_mb` (1 GB by default) is refused in the browser before any request; the server checks the name, duplicates and the size again, and its `detail` is shown on `409`/`413`/`422`.
- **Pipeline panel** ([TLD-0007](tld/0007-video-pipeline-runs.md)): shows the latest job per step from `GET /api/videos/{id}/jobs`. Body pose reads: not run yet [Run] → queued [Cancel] → `<progress>` NN % [Cancel] → cancelling… → ✓ dd/mm/yyyy HH:MM · summary [Re-run], or failed: message [Retry], or cancelled [Run]; while a job is active and `worker_online` is false it adds "worker offline: run make worker". The page polls every 1 s **only** while the job is queued, running or cancelling. Each refresh carries a sequence number, so switching video drops the previous video's in-flight answer and its timer. When the job turns done, `loadPose()` reloads the skeleton without a page reload. State changes (not every percent) are announced in an `aria-live` region kept outside the collapsible `<details>`. Run and Cancel blur themselves after a click, so `Space`/`Enter` go back to the labelling shortcuts.
- **Stroke sets** ([TLD-0012](tld/0012-stroke-sets.md)): the page opens on the best set (else the newest); the list, the timeline, the overlay badges and Save all work on the set shown. Saving on a video with no set creates `Manual` first. New, Copy and Rename ask the name in an inline form under the buttons (Enter saves, Esc cancels; a refused name keeps the form open with the error), Delete confirms. **Compare with** draws the other set as a thin lane under the timeline and one line of numbers, the shown set taken as truth: contacts paired one to one within ±0.15 s, nearest first (the rule of `engines/strokes/evaluate.py`, redone in the page since the image has no `engines/`), extra contacts, mean timing error, and pairs of the same class (volleys and overhead count as Unknown). Step 4 *Strokes* needs the pose file; each **Add analysis** adds an auto set named `Auto <date time>` and never replaces one.
- **Keys** (ignored while typing in a text field): `Space` play/pause, `,`/`.` frame, `←`/`→` ±1 s, `[`/`]` speed, `Q`/`W`/`E` mark start/contact/end, `1`–`9` type, `Enter` save, `Esc` cancel. Every key has a button too. Known gap: the single-key shortcuts can't be turned off or remapped (WCAG 2.1.4).

## Key flows

**Open a video and seek**

1. Home calls `GET /api/videos`, which scans `data/`, probes new files with OpenCV (fps, duration, size), inserts their rows, and returns the list. Home then fetches the strokes of each labelled video for the per-type totals.
2. "Label" opens `/label?video=<id>`. The Labelling page loads the list again for its switcher and points `<video>` at `/api/videos/{id}/file`. Picking another video in the switcher pushes `?video=<id>` and swaps the video without reloading the page.
3. On a seek, the browser sends `Range: bytes=…`. Starlette's `FileResponse` answers `206 Partial Content`, so the whole file is never downloaded.

**Upload a video**

1. `PUT /api/videos/upload/<name>` with the file as the raw body. The name is checked first (plain basename, video suffix, not already in `data/` or the DB), and a `Content-Length` above `max_mb` is refused before any byte is read.
2. The body streams to `data/.upload-<random>.part` (hidden and not a video suffix, so the library scan skips it), counting bytes: a chunked body that passes the limit stops with `413`. Any error or a dropped connection deletes the `.part` file.
3. `os.link` puts it at `data/<name>` (it fails, rather than overwrite, if the name appeared meanwhile), then the `.part` is removed. OpenCV probes it as the scan does; an unreadable file is deleted again (`422`). The new row comes back with `201`.

**Run a pipeline step**

1. Run → `POST /api/videos/{id}/jobs {step: "pose"}` (or `"strokes"`) inserts a `queued` row. A second click while one is active hits `one_active_job` → `409`.
2. The worker (`make worker`) claims it within a second, runs the pose step (`PosePipeline.run()`) and writes progress about once a second. The page polls `GET /api/videos/{id}/jobs` every second while a job is active; without a fresh heartbeat it shows "run `make worker`".
3. The worker writes `data/poses/<file>.json.part`, renames it into place and marks the job `done` with its summary; the page then loads the new skeleton. A `strokes` job reads that pose file and inserts a new auto stroke set and its strokes in one transaction; the page then reloads the sets. An exception marks it `failed` with its last line.
4. Cancel → `POST /api/jobs/{id}/cancel`: a queued job is `cancelled` at once; a running one turns `cancelling`, and the worker's next progress write finds it, stops, keeps the previous pose file and sets `cancelled`.

**See the skeleton**

1. On the host: Run on the Pipeline panel (with `make worker`), or `make pose VIDEO=data/clip.mp4`, writes `data/poses/clip.mp4.json` (see Pipeline). The container sees it through the `./data` mount; nothing restarts.
2. Selecting the video calls `GET /api/videos/{id}/pose`. `404` shows the hint; `200` loads the file once.
3. Every presented frame (`requestVideoFrameCallback`, and `seeked` when paused) draws that frame's skeleton.

**Upload a video** (UI side; the route is under API)

1. Home: "Upload video" opens the file picker. Over the limit → a message, no request.
2. `PUT /api/videos/upload/{encodeURIComponent(name)}` with the file as the body; `xhr.upload.onprogress` fills the bar.
3. `201` → `location.assign('/label?video=<id>')`. An error keeps you on Home with the API's `detail` (e.g. the name already exists).

**Run body pose from the Pipeline panel** (UI side; the worker is under Pipeline)

1. Run → `POST /api/videos/{id}/jobs {step: "pose"}`. `409` (already active) just refreshes the state.
2. The panel polls `GET /api/videos/{id}/jobs` every 1 s while the job is active and redraws the step; Cancel → `POST /api/jobs/{id}/cancel`.
3. On `done` the panel calls `loadPose()`; the skeleton appears on the video. Polling stops.

**Label a stroke**

1. The user marks start `Q`, contact `W`, and end `E`, picks a type `1`–`9`, and presses `Enter`.
2. `validate()` in `strokes.js` mirrors the `CHECK` constraints. It catches `start < end` and the contact window before any request is sent.
3. `POST /api/stroke-sets/{id}/strokes` (the set shown) → `INSERT`. SQLite enforces the type enum, the time order, and the foreign key.
4. `201` returns the stroke and the list reloads with it on top. A violated constraint returns `422` with its name (e.g. `end_after_start`). The UI shows it and keeps the marks.

## Where data lives

- `data/` holds the videos and `ricardovsky.db`. It is **local only**: gitignored, excluded from the Docker build context, and bind-mounted into the container, so it survives rebuilds. The footage is copyrighted and is never committed, pushed, or baked into an image.
- Pose files live in `data/poses/`, so they share its rules. Model weights (`*.pt`) and ad-hoc tracking outputs (`out*.json`, `*.mp4`) are gitignored too.
- Settings live in `ricardovsky.toml` at the repo root (gitignored; bind-mounted read-only to `/srv/ricardovsky.toml`), the host port and the folders in it too (`[server]`, `[paths]`; no `.env`). It is optional: without it every default applies. A change needs a restart of the app and the worker; each pose file's `params` records the values that made it.
- The image contains `src/` (run from source, `PYTHONPATH=/srv/src`; nothing under `engines/` is imported) and `web/`. CI builds it from a clean checkout.

## Design decisions

- [TLD-0001](tld/0001-ci-cd.md): CI/CD with separate `test` (now `engine`)/`api` jobs (the opencv wheels clash), web smoke test, and GHCR publish on `main`.
- [TLD-0002](tld/0002-video-database.md): SQLite via stdlib `sqlite3` with no ORM, constraints in the schema, videos discovered from `data/`, seconds instead of frames.
- [TLD-0003](tld/0003-video-library-player.md): video library and player in vanilla JS, with no build step.
- [TLD-0004](tld/0004-stroke-labeling.md): keyboard-first stroke labelling, with client validation mirroring the DB checks.
- [TLD-0005](tld/0005-home-and-labelling-pages.md): Home and Labelling as two static pages (no SPA router, no templates), selection in `?video=`, desktop only.
- [TLD-0006](tld/0006-body-skeleton-overlay.md): the skeleton overlay reads a stored pose file (contract v1), never runs the model on the fly.
- [TLD-0007](tld/0007-video-pipeline-runs.md): uploads as a raw `PUT` body (no `python-multipart`); a `jobs` table in the same SQLite file as the queue (no Redis/Celery); a host worker because Docker here has no GPU runtime; polling instead of server-sent events.
