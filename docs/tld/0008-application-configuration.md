# TLD-0008: Application configuration

**Status:** Implemented · **Date:** 2026-12-18 · **PR:** #12

## Goal

Make the settings that someone will actually tune (upload limit, Labelling page behaviour, pose parameters, port, data location) configurable from one place, without editing code. Each setting gets a default, a check at startup and a clear error message. Every pose file still records the values that produced it.

Roadmap: **cross-cutting**, outside the phase table. It follows up TLD-0007's hard-coded 1 GB upload limit, and it gives phases 2, 3 and 5 a place for their model knobs.

## Scope

**In:**
- an inventory of every hard-coded setting today;
- one config file plus env overrides;
- a loader with validation, used by the backend, the worker and the one-shot `make pose`;
- `GET /api/config` for the browser;
- recording the stitch thresholds in `params` (today they are missing).

**Out:**
- a settings page in the UI, or anything that writes config;
- reloading while running;
- per-video or per-run overrides from the UI (re-running pose with other params is a later TLD);
- stroke types (a DB `CHECK`, so changing them is a migration, not config);
- making the bind address configurable (`127.0.0.1` stays fixed, for security).

## Design

### Inventory

| Group | Setting today | Where | Becomes |
|---|---|---|---|
| Server | published port `8000` | `compose.yaml:7`, `Makefile:1` | `RICARDOVSKY_PORT` in `.env` (compose needs it before Python starts) |
| | bind `127.0.0.1`, container port `8000`, `0.0.0.0` inside | compose, `Dockerfile:9-12` | constant: security / internal |
| Storage | data dir `data` (`RICARDOVSKY_DATA`) | `app/db.py:7` | `RICARDOVSKY_DATA` in `.env` (compose mounts it) |
| | `ricardovsky.db`, `poses/<file>.json`, `.worker`, SQLite `busy_timeout` | `db.py`, `main.py`, TLD-0007 | constant: the layout both processes rely on |
| Upload | max size 1 GB | TLD-0007 | `upload.max_mb = 1024` |
| | extensions `.mp4 .webm .mov` (scan and upload) | `app/main.py:18` | `upload.extensions` |
| Labelling UI | contact badge `0.2` s | `label.js:127` | `ui.contact_show_s` |
| | speeds `0.25 0.5 1` | `label.html:53-56` | `ui.playback_rates` |
| | layer defaults Overlay on, Skeleton on, Raw points off | `label.js:158` | `ui.layers` |
| | skeleton line `height/180`, dots `×1.6` / `×0.8` | `label.js:202-240` | `ui.skeleton_scale = 1.0` (the one thickness control `ui-ux-designer` asks for) |
| | pose/video mismatch tolerance: 1 frame, 0.01 fps | `label.js:186` | constant: a correctness check |
| | health poll 10 s; Pipeline poll 1 s | `common.js:18`; TLD-0007 | constant (no one tunes it) |
| Pose engine | `model = yolo26m-pose.pt`, `tracker = botsort.yaml` | `track.py:24,168` | `pose.model`, `pose.tracker` |
| | `conf 0.5`, `max_gap_s 0.25`, `window_s 0.15` | `track.py:98,169-171` | `pose.conf`, `pose.max_gap_s`, `pose.window_s` |
| | `polyorder 2` (hard-coded, not a flag) | `track.py:182` | `pose.polyorder` |
| | stitch `max_wait_s 0.5`, `min_height 0.5`, `min_seed_s 1.0`: **not flags and not in `params`** | `track.py:27` | `pose.max_wait_s`, `pose.min_height`, `pose.min_seed_s`, now recorded |
| | minimum window of 5 frames | `track.py:111` | constant: Savitzky-Golay needs it |
| Worker | idle poll 1 s, heartbeat 2 s, offline after 10 s, progress about 1 s | TLD-0007 | constant (no one tunes it) |

A row marked "constant" stays a named constant in the module that uses it. Promoting one later is one key and one check.

### One source, two files

```mermaid
flowchart LR
  D[defaults in code] --> F["ricardovsky.toml<br/>(gitignored; ricardovsky.example.toml committed)"] --> E["env RICARDOVSKY_&lt;SECTION&gt;_&lt;KEY&gt;"] --> C[shared/config.py load]
  C --> BE[backend: upload, GET /api/config]
  C --> WK[worker: PoseParams → engine → params in the pose file]
  BE -->|ui + upload keys only| FE[browser]
  ENV[".env: RICARDOVSKY_PORT, RICARDOVSKY_DATA<br/>(.env.example committed)"] --> DC[compose: port, data mount] & WK
```

- **Precedence:** code defaults < `ricardovsky.toml` < env vars. An env value is parsed as a TOML literal (`RICARDOVSKY_POSE_CONF=0.4`, `RICARDOVSKY_UI_PLAYBACK_RATES='[0.1, 0.25, 1]'`); a bare word is taken as a string. `RICARDOVSKY_CONFIG` names another file.
- **Why two files:** Docker reads `.env` natively, but it can't read TOML. So only the two settings that compose itself needs (the host port, the host data dir) go in `.env`, which compose loads automatically. Everything Python reads lives in TOML. Inside the container, compose sets `RICARDOVSKY_DATA=/srv/data`, and the mount is `${RICARDOVSKY_DATA:-./data}:/srv/data`.
- **The file:** `ricardovsky.toml` at the repo root, stdlib `tomllib`, read-only. A missing file means all defaults, so a fresh clone works. `ricardovsky.example.toml` lists every key with its default and one comment.

```toml
[upload]
max_mb = 1024
extensions = [".mp4", ".webm", ".mov"]

[ui]
contact_show_s = 0.2
playback_rates = [0.25, 0.5, 1]
layers = { overlay = true, skeleton = true, raw_points = false }
skeleton_scale = 1.0

[pose]
model = "yolo26m-pose.pt"
tracker = "botsort.yaml"
conf = 0.5
max_gap_s = 0.25
window_s = 0.15
polyorder = 2
max_wait_s = 0.5
min_height = 0.5
min_seed_s = 1.0
```

### Placement and ownership (needs TLD-0009)

- **`shared/config.py`** (stdlib, imported by the backend and the worker) provides `load()`, which returns frozen dataclasses for `upload` and `ui`, plus the `[pose]` table as a plain dict. It is cached, so it is read once per process.
- **The pose engine owns its knobs.** `PoseParams` (a frozen dataclass in `engines/pose/pipeline.py`) holds the names, defaults and range checks: `0 < conf ≤ 1`, `window_s > 0`, `polyorder < 5`, and so on. That way the CV rules stay with the CV code, and the backend (which has no numpy) never imports them. The worker builds `PoseParams(**cfg.pose)` at startup. The one-shot `python -m worker pose` does the same, and its `--conf/--max-gap/--window` flags override it.
- **Run params (`mlops`):** `pipeline.run` writes `asdict(params)` + `ultralytics` + `commit` into the file's `params`, so a pose file always says which values made it, whether they came from a default, the file, an env var or a flag. The three stitch keys are new to `params`. The change is additive and contract v1 stays version 1 (the page doesn't read `params`).

### Validation and errors

`load()` checks the following at startup:
- unknown sections or keys (typo protection);
- each value's type against its default;
- ranges: `max_mb > 0`, extensions start with `.`, rates are positive, `skeleton_scale > 0`.

The backend calls it first thing in `lifespan`, before `migrate()`, and refuses to start. The worker does the same, plus `PoseParams`. The error names the source, the key, the value and what was expected:

```
ricardovsky.toml: pose.conf = 1.5: expected 0 < conf <= 1
```

The backend doesn't validate `[pose]`, since it doesn't use it. A bad pose value stops only the worker and `make pose`.

### Browser

`GET /api/config` returns an explicit allowlist: `{ui: {...}, upload: {max_mb, extensions}}`. It never includes paths or pose internals. `common.js` fetches it once (`CONFIG`, a promise). `label.js` and the upload control await it before they set the speeds, the layer defaults, the badge duration and the file check before upload (`accept=` + size). JS carries no copy of the defaults.

### Restart-only

Everything is read once at process start:
- a TOML change takes effect after `make restart` (app) and a restart of `make worker`;
- a `.env` change needs `make deploy` (the container is recreated);
- the browser sees new `ui` values on its next page load after the restart.

Jobs already queued run with the worker's params at the time they run, and the file records them.

### Docker

- compose bind-mounts `./ricardovsky.toml:/srv/ricardovsky.toml:ro`.
- `make deploy` and `make dev` run `touch ricardovsky.toml` first, so Docker never creates a directory in its place (the same trap as `mkdir -p data` today). An empty file is valid TOML.
- `.gitignore` gains `ricardovsky.toml`. `.env` is already ignored.

## Alternatives considered

- **pydantic-settings:** typed env and file loading, but it is a new dependency in both environments, and the host `.venv` has no pydantic. The stdlib loader is about 60 lines.
- **`.env` only (flat `KEY=VALUE` for everything):** compose-native, one file. But lists and tables (rates, layers) become comma strings, there are no sections, and Python needs a hand-written parser. We keep `.env` for the two keys Docker must see.
- **YAML:** needs PyYAML, and has no stdlib reader. **JSON:** no comments, so it can't document itself. **INI (`configparser`):** stdlib, but every value is an untyped string, and lists need conventions.
- **Env vars only:** right for containers, but painful for about 15 keys with lists. They stay as the override layer.
- **Config in `data/`:** no extra mount, but it mixes settings with copyrighted footage, and the example file would live away from its copy.
- **The engine reads config itself:** it breaks TLD-0009's rule that engines are pure. Params come in as arguments.

## Risks and open questions

- **Order: TLD-0009 first, then this one.** The loader needs `shared/`, which both environments import, and `PoseParams` needs `engines/pose/pipeline.py`. Built first, this would land in `app/` and in `track.py`'s CLI, and then move again in TLD-0009, touching every call site twice. TLD-0009 is behaviour-preserving, so its checks are simplest against code whose behaviour hasn't changed yet.
- **Config drift between processes:** the app and the worker read the same file but start at different times, so a changed value applies to one until the other restarts. Restart-only makes this explicit. The pose file's `params` shows what was used.
- **An absolute `data_dir`** that only exists on the host would break the container. That is why the data dir is a compose-level `.env` setting, not a TOML key.
- Open: should **"Server"** be only the port (`.env`)? (Proposal: yes. The app has no other server setting worth tuning, and the bind address stays `127.0.0.1`.)
- Open: should any "constant" rows be promoted to config: polling intervals, worker timings, the mismatch tolerance? (Proposal: no, until someone wants to change one.)
- Open: should `ui.layers` defaults beat the user's saved toggles in `localStorage`? (Proposal: no. Config sets the first-visit default, and the user's choice wins after that.)

## Acceptance criteria

- [x] With no `ricardovsky.toml` and no `.env`, everything behaves exactly as today (fresh clone, `make deploy`, CI).
- [x] `tests/test_config.py` covers:
  - defaults;
  - a file value overriding a default;
  - an env value overriding the file;
  - an unknown key, a wrong type and an out-of-range value each failing with the message format above;
  - `ricardovsky.example.toml` loading cleanly and naming every key (`upload`, `ui`, and every `PoseParams` field), so the docs can't drift.
- [x] `test_api.py` covers:
  - `GET /api/config` returns exactly the allowlist;
  - an upload over `upload.max_mb` → `413` with a small configured limit;
  - an extension not in `upload.extensions` → refused, and such files are not scanned.
- [x] `test_pose.py`: `PoseParams` rejects bad values, and `run` records every field in `params`. `test_worker.py`: the worker refuses to start on a bad `[pose]`.
- [ ] Changing `ui.playback_rates` and `ui.contact_show_s` in the file, then `make restart`, changes the Labelling page after a reload. `RICARDOVSKY_PORT=8010` in `.env` serves on `127.0.0.1:8010`.
- [x] `docs/architecture.md` (config section, `/api/config` in the API table) and the README (how to configure) are updated. CI is green.

**As built:**
- `PoseParams` lives in `engines/pose/params.py` (stdlib only), so the worker checks `[pose]` at startup without importing torch. It also carries `max_overlap_s`, the cross-fade threshold added after this TLD was drafted.
- `load()` returns plain dicts, not dataclasses; `config.pose_params()` turns `[pose]` into `PoseParams` and names the source of a bad value.
- `common.js` loads `CONFIG` with a top-level `await`, so every module that imports it starts with the settings in hand.
- The `test_pose.py` criterion is covered in `tests/test_config.py` (`PoseParams` checks, the example naming every field); `run` recording every field was checked with one `python -m worker pose` run (env and flag values both land in `params`).
- Open questions: taken as proposed (port only in `.env`; constants stay constants; saved toggles beat `ui.layers`).

## Rollout and rollback

All of this is additive, and the defaults equal today's values. Rollback: revert the PR and delete the local `ricardovsky.toml`. Pose files written meanwhile carry three extra `params` keys, which older code ignores.

## Tasks

Starts after TLD-0009's step 5 (`shared/` and `engines/pose/` exist).

- [x] **A: `config-core`.** Write `shared/config.py`, `ricardovsky.example.toml`, `.gitignore`, `PoseParams` + `params` recording, and the worker and one-shot wiring. Write `tests/test_config.py` and extend `test_pose.py`/`test_worker.py`. Add `.env.example`, the compose port, data and config mount, and the Makefile `touch` + `-include .env`.
- [x] **B: `config-ui`.** Add `GET /api/config` + tests, and make the upload limit and extensions read from config. Wire `common.js` `CONFIG` into `label.js` and the upload control (speeds, layers, badge, skeleton scale, the size check before upload). Run the browser check.
- B stacks on A. They could run in parallel against the `load()` interface above, but B's backend part is a few lines, so one agent for both is also fine (the owner decides).
- Then the senior-engineer gate, and the PR(s).

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| Loader, precedence, validation, `shared/` placement | `codebase-design` | A / `config-core` |
| `.env`, compose mount, Makefile, `.gitignore` | `devops` | A / `config-core` |
| `PoseParams`, ranges, params recorded per run | `cv-engineer` + `mlops` | A / `config-core` |
| `/api/config` allowlist, upload limit from config | `devops` (trust boundary) | B / `config-ui` |
| Speeds, layers, badge, skeleton scale, client size check | `ui-ux-designer` | B / `config-ui` |
| Theory note (config layering, 12-factor) | `mentor` | A |
| Review before the PR | `senior-engineer` | — |
