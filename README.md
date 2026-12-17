# Ricardovsky

[![CI](https://github.com/LucasNobrega/Ricardovsky/actions/workflows/ci.yml/badge.svg)](https://github.com/LucasNobrega/Ricardovsky/actions/workflows/ci.yml)

Biomechanical analysis of tennis player's techniques

Architecture: [docs/architecture.md](docs/architecture.md).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# GTX 10xx (Pascal) only: newest torch wheels dropped it, use the CUDA 12.6 build
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 --force-reinstall
```

## Usage

```bash
.venv/bin/python track.py match.mp4 -o out.mp4   # -> out.mp4 (overlay) + out.json (keypoints)
.venv/bin/python test_track.py                   # smoothing self-check
```

Overlay: blue = player's left side, orange = right, green dots = raw detections (before smoothing).

## Web prototype

Video library + stroke API ([TLD-0002](docs/tld/0002-video-database.md)): drop videos into `data/` (gitignored, bind-mounted into the container); metadata and strokes live in `data/ricardovsky.db` (SQLite). Runs in a container, no torch:

```bash
make deploy    # build, start, wait until healthy -> http://localhost:8000
make dev       # same container, app/ bind-mounted + uvicorn --reload (edits show up live)
make status    # container state + health
make logs      # follow logs
make restart   # down + deploy
make down      # stop
make venv-app  # once: .venv-app for the web app tests (opencv-python-headless clashes with .venv)
make test      # ruff + test_api.py + test_track.py, as CI does
```

Open http://localhost:8000, pick a video from the list, and label strokes in the panel beside it ([TLD-0003](docs/tld/0003-video-library-player.md), [TLD-0004](docs/tld/0004-stroke-labeling.md)): pause, step with `,` / `.`, press `Q` at the start, `W` at contact, `E` at the end, a number `1`–`7` for the type, then `Enter`. All shortcuts are under "Keyboard shortcuts" on the page.

## CI/CD

GitHub Actions ([ci.yml](.github/workflows/ci.yml)): every PR runs ruff + the tracking self-check (CPU torch) + the API tests (`test_api.py`) and smoke-tests the web container; pushes to `main` also publish `ghcr.io/lucasnobrega/ricardovsky-web`. Design: [TLD-0001](docs/tld/0001-ci-cd.md).
