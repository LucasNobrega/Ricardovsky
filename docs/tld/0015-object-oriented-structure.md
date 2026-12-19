# TLD-0015: Object-oriented structure, pluggable algorithms

**Status:** Implemented · **Date:** 2026-12-19 · **PR:** #31 (layout), #32 (core), #33 (backend), #34 (engines), #35 (frontend)

## Goal

Restructure the codebase (cross-cutting; it serves every roadmap phase) so that:
- every algorithm sits behind an abstract class, and the config file chooses its implementation (strategy pattern);
- long functions are split into named stages;
- the backend, the worker and the frontend are built from classes with one job each;
- one place wires everything together (the composition root);
- the code lives in one folder, not spread over the repo root.

Behaviour does not change. The API, the DB schema, the pose and objects file contracts, the pages and the Makefile commands all stay as they are. The tests keep their assertions, and only their imports move.

## Scope

**In:**
- the new layout;
- the strategy interfaces with today's algorithms as their first implementations;
- the registry and composition root;
- the services and repositories in the backend;
- the worker's steps as classes;
- the frontend layers and panels as classes;
- the config file choosing the implementations.

**Out:**
- new algorithms; the second implementations come with their own tickets: the court model of #28, WASB for the ball, a learned stroke classifier in phase 6;
- schema or API changes;
- new dependencies (no DI framework: a registry dict and the stdlib `abc`).

## Design

### Layout

```
ricardovsky/                     repo root: only config, docs, tests and tooling
├── pyproject.toml               the package (src layout): `pip install -e .` in both venvs; replaces sys.path tricks
├── src/ricardovsky/
│   ├── app.py                   composition root: Settings -> Registry -> the chosen strategies -> services, steps
│   ├── config.py                Settings (typed dataclasses per section, loaded from ricardovsky.toml + env)
│   ├── registry.py              Registry: "kind/name" -> implementation class; @register decorator
│   ├── domain/                  the model, no I/O: CourtModel, Court (homography), Net, Camera, Video, Shot,
│   │                            BallTrack, Flight, Event, Racket, Pose, Stroke, StrokeSet, Job
│   ├── storage/                 Database (connect, migrate; migrations/*.sql), DataDir (the data/ layout),
│   │                            one Repository per table group (VideoRepo, StrokeRepo, CourtRepo, JobRepo)
│   ├── engines/                 the algorithms: per task an abstract base + implementations
│   │   ├── pose/                PoseEstimator, PlayerStitcher, Smoother
│   │   ├── court/               CourtDetector (+ its stages), CameraCalibrator
│   │   ├── ball/                BallDetector, CandidatePicker, FlightTracker, EventClassifier
│   │   ├── racket/              RacketDetector, NearRacketSelector, RacketTrainer
│   │   └── strokes/             StrokeSpotter, StrokeEvaluator
│   ├── api/                     FastAPI: create_app(), one router per resource (thin), one Service per resource
│   └── worker/                  Worker (loop, claim, heartbeat, recovery), Step (abstract) + PoseStep, CourtStep,
│                                ObjectsStep, StrokesStep; cli.py (pose, eval-strokes, train-racket, service)
├── web/                         the frontend (was frontend/): pages, css, js/ (classes, below)
├── tests/
└── docs/
```

- **Removed at the root:** `backend/`, `shared/`, `worker/`, `engines/` and `frontend/` move in; the stray weights move to `data/models/`; the stale `app/` goes.
- **The two venvs stay:** the app image installs the package without torch. A test checks that `api/`, `storage/` and `domain/` never import `engines/` at module level. It replaces today's rule that engines import no project package; the rule is now one-way: engines may use `domain/`, nothing in `api/` loads torch.

### Strategy interfaces

Each task has an abstract base class in `engines/<task>/base.py` and implementations beside it. Each implementation:
- registers under a name;
- takes its own `Params` dataclass, read from its config section.

```python
class CourtDetector(ABC):
    @abstractmethod
    def detect(self, video: VideoSource, progress: Progress) -> CourtTrack: ...

@register("court", "line_fit")
class LineFitCourtDetector(CourtDetector):          # today's Farin pipeline, as stages
    Params = LineFitParams
    def __init__(self, params, mask: LineMask, lines: LineExtractor, hypotheses: HypothesisGenerator,
                 scorer: CourtScorer, refiner: CourtRefiner, tracker: ShotTracker): ...
```

| Task | Base class | First implementation (today's code) | Next (own tickets) |
|---|---|---|---|
| Body pose | `PoseEstimator` | `YoloPoseEstimator` (YOLO26 + BoT-SORT) | other pose models |
| Near player | `PlayerStitcher` | `HeightStitcher` | far player (#18) |
| Smoothing | `Smoother` | `SavitzkyGolaySmoother` | Kalman |
| Court | `CourtDetector` | `LineFitCourtDetector` | keypoint model (#28) |
| Camera | `CameraCalibrator` | `ZhangCalibrator` (the net, #24) | full calibration (#28) |
| Ball | `BallDetector` | `TrackNetV3Detector` | `WasbDetector` |
| Ball track | `CandidatePicker`, `FlightTracker`, `EventClassifier` | `NearestPicker`, `QuadraticFlightTracker`, `CourtEventClassifier` | — |
| Racket | `RacketDetector`, `NearRacketSelector` | `YoloRacketDetector`, `WristSelector` | — |
| Strokes | `StrokeSpotter` | `RuleStrokeSpotter` | learned (phase 6) |

**Stages, not long functions.** A pipeline is a class whose `run()` reads as its stages, each a small class or method with one job. For example, `CourtRefiner.refine()` today is one 30-line function; it becomes:

```python
class LineRefiner(CourtRefiner):
    def refine(self, court: Court, mask: LineMask) -> Court:
        pixels = mask.pixels()
        image_lines = {line: self.fit_line(self.pixels_near(line, court, pixels)) for line in court.model.lines}
        crossings = self.crossings(image_lines, court.model)
        return court.refit(crossings) if len(crossings) >= self.params.min_points else court
```

**Config chooses.** Each section names the implementation, and the implementation's parameters sit under it. A wrong name or parameter stops the start with a message naming the key, as today:

```toml
[court]
detector = "line_fit"          # registered: line_fit
[court.line_fit]
work_width = 1280
min_score = 0.75

[ball]
detector = "tracknet_v3"       # registered: tracknet_v3
```

`app.py` is the only place that reads `Settings` and builds objects. Nothing else calls `config.load()` or constructs a strategy itself.

### Backend

- **Routers** only translate HTTP: parse, call one service method, map domain errors to status codes (`NotFound` → 404, `Conflict` → 409, `Invalid` → 422) in one exception handler.
- **Services** (`VideoService`, `StrokeService`, `CourtService`, `JobService`, `UploadService`) hold the rules, for example "the objects step needs a pose file" or "re-fit the court through the pinned points".
- **Repositories** hold the SQL, and only they see `sqlite3`.
- **Domain objects** carry the geometry. `Court` owns its homography and `refit(pinned)`; `Net(court, camera)` gives the ground line, posts and tape; `Camera.from_homography()` is the calibration.

### Worker

- `Worker` owns the loop, the claim, the heartbeat, the lock and recovery.
- Each step is a `Step` subclass with a `name`, `needs` (e.g. `ObjectsStep.needs = {"pose"}`, which the `JobService` checks too) and `run(video, progress) -> summary`. Steps get their strategies from the composition root.
- `cli.py` holds the one-off commands.

### Frontend (`web/js/`)

- `ApiClient`: every fetch.
- `Player`: the video, frames, seeking.
- `Overlay`: owns the canvases and the layer toggles.
- `Layer`: an abstract base with `load(video)`, `draw(frame)` and `toggle`. Implementations: `SkeletonLayer`, `CourtLayer` (with `NetDrawer`), `BallLayer`, `RacketLayer`. Adding a layer means writing one class and registering it with the `Overlay`.
- Panels: `StrokeEditor`, `PipelinePanel`, `CourtEditor`, `VideoSwitcher`, `MetadataForm`.
- `label.js` and `home.js` become thin entry points that build the page's objects. There is no framework and no build step, as now (ES classes, native modules).

## Alternatives considered

| Option | Verdict | Why |
|---|---|---|
| A DI framework (dependency-injector, punq) | no | a dict registry and one composition root do it in ~40 lines; one more dependency for no gain |
| `typing.Protocol` instead of ABCs | no | ABCs fail at construction when a method is missing and say so in the class; the owner asked for abstract classes |
| Keep `backend/`, `worker/` … at the root, only add classes | no | the owner wants one code folder; the src layout also ends the `sys.path` and cwd assumptions |
| A frontend framework (React, Lit) | no | a build step and a dependency; ES classes give the structure asked for |
| One PR for everything | no | thousands of moved lines are unreviewable; five PRs, each green on its own (Tasks) |

## Risks and open questions

- **More files and indirection.** One-implementation interfaces cost reading time until their second implementation arrives. Accepted by the owner; each base class names the ticket that brings its next implementation.
- **Open branches:** the racket branch (TLD-0011, PR 2, waiting for training) and #29 (the net). Both touch files this moves. **Order:** merge #29 and the racket PR first, then start this, so neither needs rebasing across a move.
- **Deploy:** the image and the systemd unit change paths (`ricardovsky.api:app`, `python -m ricardovsky.worker`). `make deploy` must keep working; CI's `web` job checks it.
- **Owner data:** none moves. `data/`, the DB and its migrations (same SQL, new folder) are unchanged, so `PRAGMA user_version` continues.

## Acceptance criteria

- [x] The root holds only `src/`, `web/`, `tests/`, `docs/` and tooling files; `app/` and the stray weights are gone. As built: the two root weights are untracked and stay, since `[pose] model` and `make train-racket` read them from the checkout; moving them goes with a config default change.
- [x] Every algorithm in the table is an implementation of its base class, registered by name; a test builds each from a config and fails on an unknown name with the key in the message.
- [x] `ricardovsky.example.toml` lists each section's `detector` (or equivalent) and the implementation's parameters; `test_config` checks the example names every key.
- [x] No function over ~25 lines in `src/` without stages; ruff with a complexity limit (`C901`, max 10) in CI.
- [x] Routers hold no SQL and no rules; repositories hold all SQL; an import test enforces that `api/` never loads `engines/` at module level.
- [x] Frontend: one class per layer and panel; `label.js` and `home.js` under 60 lines each; browser check of both pages, console clean.
- [x] Behaviour unchanged: every existing test passes with only import changes; the pose, objects and court outputs on one clip are byte-identical before and after (the `params.commit` field aside); `make deploy` healthy; CI green.
- [x] `docs/architecture.md` rewritten for the new structure; README commands unchanged.

## Rollout and rollback

Five PRs in order, each behaviour-preserving and green on its own. Rollback is a revert of the PR. The DB is never touched; `make deploy` after each merge.

## Tasks

- [x] **PR 1, layout:** `pyproject.toml`, `src/ricardovsky/` and `web/`; move the code without changing it; update the Dockerfile, the compose files, the Makefile, CI and the systemd unit; remove `app/` and the stray weights.
- [x] **PR 2, core:** `config.py` (typed Settings), `app.py`, `domain/` (Court, Net, Camera, errors), `storage/` (Database, DataDir, repositories). As built: `registry.py` moves to PR 4 with the first strategies it registers; rows stay dicts (no row dataclasses until a rule needs a type).
- [x] **PR 3, backend:** services and thin routers on top of PR 2.
- [x] **PR 4, engines and worker:** base classes, today's algorithms as implementations split into stages, config sections choosing them, `Step` classes, `Worker`, `cli.py`. As built: `registry.py` lands here; the engine sections stay flat (`[court] detector = "line_fit"` beside its parameters, not `[court.line_fit]`), so an existing `ricardovsky.toml` keeps working; `objects/` became `ball/` and `racket/`; the camera stays `domain/geometry.Camera` (the API draws the net with it) rather than an engine strategy; ruff C901 (max 10) is on in `pyproject.toml`.
- [x] **PR 5, frontend:** `ApiClient`, `Player`, `Overlay` + `Layer` classes, panels, thin entry points. As built: the scripts move to `web/js/` (`layers/`, `panels/`); the stroke and contact badges are a DOM `Layer` (`StrokeBadges`); the strokes panel is a `StrokeStore` shown by `StrokeEditor`, `StrokeSets` and `StrokeList`; Home gets `LibraryTable`, `TypeTotals` and `Uploader`.

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| PR 1 layout | `devops` | inline, `refactor-layout` |
| PR 2–3 core and backend | `db-manager`, `senior-engineer` | inline, one branch each |
| PR 4 engines and worker | `cv-engineer`, `mlops` | inline |
| PR 5 frontend | `ui-ux-designer` | inline |
