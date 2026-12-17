# Ricardovsky
Biomechanical analysis of tennis player's techniques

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
