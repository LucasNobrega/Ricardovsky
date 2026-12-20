# Ricardovsky

[![CI](https://github.com/LucasNobrega/Ricardovsky/actions/workflows/ci.yml/badge.svg)](https://github.com/LucasNobrega/Ricardovsky/actions/workflows/ci.yml)

Biomechanical analysis of tennis player's techniques

Where the project stands and what comes next: [docs/roadmap.md](docs/roadmap.md).

Architecture: [docs/architecture.md](docs/architecture.md).

[Engineering and product evaluation · 20 December 2026](docs/evaluation-2026-12-20.md)

| Directory | What | Runs in |
|---|---|---|
| `web/` | the two pages (vanilla JS, no build step) | the browser |
| `src/ricardovsky/api/` | FastAPI app and its API | Docker image (`make deploy`), `.venv-app` |
| `src/ricardovsky/` `config.py`, `storage/`, `domain/` | settings, SQLite access and the `data/` layout, the court model; stdlib only | both |
| `src/ricardovsky/worker/` | runs the queued jobs (a systemd user service `make deploy` starts) or one file (`make pose`) | host `.venv`, GPU |
| `src/ricardovsky/engines/` | pose, court, ball, racket, strokes | host `.venv`, GPU |
| `tests/` | `python -m tests.<name>` from the repo root (`make test`) | both |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-engine.txt
.venv/bin/pip install --no-deps -e .   # the ricardovsky package (src/), editable
# GTX 10xx (Pascal) only: newest torch wheels dropped it, use the CUDA 12.6 build
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 --force-reinstall
```

## Usage

```bash
make deploy                                      # the web app, then the worker as a systemd user service on this PC
make worker-logs                                 # follow the worker's log
make worker                                      # the worker in the foreground, for debugging (stop the service first)
make pose VIDEO=data/match.mp4                   # -> data/poses/match.mp4.json (near player's keypoints; no DB, so no court: the far player comes from the Body pose job)
make eval-strokes                                # stroke spotting vs your labels: a markdown report (ARGS="--spotter rules": v1)
make train-strokes ARGS="--test VIDEO"           # the learned stroke spotter (TLD-0031) on your labels, VIDEO held out (minutes, CPU is fine)
make train-strokes ARGS="--test-camera side"     # ... every video with that Camera (Details) held out: a view it never trained on
make eval-racket                                 # racket tracking vs RacketVision's test labels (ARGS="--tracker interp"; GPU once)
make dataset-racket                              # the Racket page's labels as a dataset, split by video (TLD-0027)
make train-racket                                # racket keypoints (TLD-0011): fine-tune on RacketVision tennis + ours (GPU, up to 8 h); kept only if better on our test
make kaggle-racket                               # ... or on a free Kaggle GPU: the set as data/kaggle/racket-data.zip; kaggle/train_racket.py says how
make train-racket ARGS="--weights racket-best.pt"  # score Kaggle's weights against the current model, promote only if better
.venv/bin/python -m ricardovsky.worker pose match.mp4 -o out.json --render out.mp4   # same, plus a video with the skeleton burned in
.venv/bin/python -m tests.test_pose             # stitching, smoothing and JSON contract self-check
.venv/bin/python -m tests.test_worker           # worker: claim, cancel, crash recovery, atomic write (no GPU)
```

The worker runs the jobs queued from the Pipeline panel (body pose, court, ball, strokes). It runs in the host `.venv` (the app container has no torch and Docker here has no GPU) and shares `data/ricardovsky.db` with the app. `make deploy` starts the app, which migrates the DB, then installs and restarts the worker as the systemd user service `ricardovsky-worker`: it restarts after a crash, and `make down` stops it. A deploy restarts it, so a job running at that moment fails and needs a Retry. Where it runs is `[worker] host` in `ricardovsky.toml`; only `"local"` (this PC) for now ([TLD-0013](docs/tld/0013-managed-worker.md)). A user service starts at login; to start it at boot like the app, run once `sudo loginctl enable-linger $USER`. Only one worker runs per `data/`, so stop the service (`systemctl --user stop ricardovsky-worker`) before `make worker` ([TLD-0007](docs/tld/0007-video-pipeline-runs.md)).

The JSON format and the near-player rule are described in [docs/architecture.md](docs/architecture.md#pipeline). In the rendered video, blue is the player's left side, orange the right side, and the green dots are the raw detections before smoothing.

## Web prototype

Video library + stroke API ([TLD-0002](docs/tld/0002-video-database.md)): drop videos into `data/` (gitignored, bind-mounted into the container); metadata and strokes live in `data/ricardovsky.db` (SQLite). Runs in a container, no torch:

```bash
make deploy    # build, start, wait until healthy -> http://localhost:8000
make dev       # same container, src/ and web/ bind-mounted + uvicorn --reload (edits show up live)
make status    # container state + health
make logs      # follow logs
make restart   # down + deploy
make down      # stop
make venv-app  # once: .venv-app for the web app tests (opencv-python-headless clashes with .venv)
make test      # ruff + tests/test_api.py, test_config.py, test_pose.py, test_worker.py, as CI does
```

Open http://localhost:8000: **Upload video** on Home adds a file to `data/` (`.mp4`, `.webm` or `.mov`, up to 1 GB by default). **How to film** under it says where to put the camera (behind the baseline, 2 m or more up, the whole court in the picture), and after an upload the Strokes page checks the camera on a few frames and says what to change; **Check camera** there runs it again ([TLD-0025](docs/tld/0025-capture-guide.md)). **Home** lists the videos with their labelling progress and stroke totals; **Label** on a row opens the **Strokes** page (`/label?video=<id>`). The search bar under the nav switches video: type any words of the name, player, tournament or year, in any order, accents and a typo forgiven, then `↓` and `Enter`; `/` jumps to it ([TLD-0003](docs/tld/0003-video-library-player.md), [TLD-0004](docs/tld/0004-stroke-labeling.md), [TLD-0005](docs/tld/0005-home-and-labelling-pages.md)). Label strokes in the panel beside the video: pause, step with `,` / `.`, press `Q` at the start, `W` at contact, `E` at the end, a number `1`–`9` for the type, then `Enter`. **Delete last** (`Backspace`) deletes the last stroke you added, live or by hand. Or press `L` for **Live** and hold a key through each stroke while the video plays: `Q` backhand, `W` serve, `E` forehand, `A` / `D` backhand / forehand slice, `S` anything else ([TLD-0030](docs/tld/0030-live-stroke-labelling.md)). **Motion**, under the court map, draws the stroke under the playhead as a body chain: when the pelvis, trunk, elbow and racket each turn fastest, with head speed, racket drop, lag, contact point and finish ([TLD-0029](docs/tld/0029-motion-model.md)). **Racket** (`/training`) labels frames for the models: each racket in a frame boxed with its 5 points, starting from the model's guess; `N` saves and shows the next frame ([TLD-0026](docs/tld/0026-training-data-page.md)). All shortcuts are under "Keyboard shortcuts" on the page. Each video can hold several **stroke sets** ([TLD-0012](docs/tld/0012-stroke-sets.md)): your labels, and one per run of the Strokes step on the Pipeline panel. Pick one to view and edit, compare it with another, and mark the best one; Home counts the best. **Court** on the Pipeline panel finds the court in every camera shot; the Court layer draws it over the video, with the net and the court division under it, and **Edit court** lets you drag its points where the lines really are: the court re-fits, and a re-run keeps your edits ([TLD-0014](docs/tld/0014-court-geometry.md)). **Ball and racket** (after Body pose) tracks the ball and finds its bounces, and the near player's racket once `make train-racket` has made its weights (it downloads RacketVision's tennis clips, ~1.8 GB, MIT, into `data/datasets/`); the Ball layer draws the ball with a short trail, hollow where it was filled in between detections, the Racket layer the racket's head and handle. Its first run downloads the model weights (44 MB, [RacketVision](https://github.com/OrcustD/RacketVision), MIT) into `data/models/` ([TLD-0011](docs/tld/0011-ball-and-racket-tracking.md)).

**Settings** ([TLD-0008](docs/tld/0008-application-configuration.md)): copy `ricardovsky.example.toml` to `ricardovsky.toml` and keep the keys you change (upload limit, playback speeds, layer defaults, skeleton thickness, pose parameters). An env var overrides a key: `RICARDOVSKY_POSE_CONF=0.4`. Every algorithm stays available: each engine section names the one to use (`[racket] tracker = "held"`, `"interp"` or `"none"`; `[strokes] spotter = "fusion"`, `"rules"`, `"learned"` or `"hybrid"`), and switching back is that one line, with the other algorithms' settings left in place. `[racket.interp]` (a table per algorithm) holds values for one algorithm only. To compare without editing: `RICARDOVSKY_RACKET_TRACKER=interp make eval-racket`. The host port (`[server]`) and the folders (`[paths]`) are settings too: `[paths] videos = "/path/on/a/big/disk"` keeps the videos and uploads there and the rest in `data/`; `make`, the app and the worker all read them. Restart after a change: `make restart`, and the worker. A bad value stops the app or worker with a message naming the file or variable, the key and what was expected.

## CI/CD

GitHub Actions ([ci.yml](.github/workflows/ci.yml)): every PR runs ruff + the pose engine and worker self-checks (`engine` job, CPU torch) + the API tests (`tests/test_api.py`) and smoke-tests the web container; pushes to `main` also publish `ghcr.io/lucasnobrega/ricardovsky-web`. Design: [TLD-0001](docs/tld/0001-ci-cd.md).
