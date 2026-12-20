"""Racket keypoints on a Kaggle GPU (TLD-0027): make train-racket's fine-tune, on the zip make kaggle-racket builds.

Kaggle: upload data/kaggle/racket-data.zip as a private dataset; New Notebook; Settings: Accelerator GPU T4 (or P100),
Internet on; Add Input: that dataset; paste this file into a cell; Save Version -> Save & Run All (it keeps running
with the tab closed). When it's done, download racket-best.pt and racket-best.json from the version's Output and run
make train-racket ARGS="--weights racket-best.pt": that scores it against the current model, promoting it only if better.
"""
import glob
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.244"], check=True)  # requirements-engine.txt
from ultralytics import YOLO

FLIP = [0, 1, 2, 4, 3]  # as engines/racket/train.py
OUT = Path("/kaggle/working")


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}/images", recursive=True)
    return Path(hits[0]).parent if hits else None


sets = [d for d in (find("racket-yolo"), find("racket-own")) if d]
assert sets and sets[0].name == "racket-yolo", "no racket-yolo/ under /kaggle/input: add the dataset (Add Input)"
print("sets:", sets, flush=True)
dirs = {s: [str(d / "images" / s) for d in sets if (d / "images" / s).is_dir()] for s in ("train", "val")}
(OUT / "racket.yaml").write_text(f"path: {OUT}\ntrain: {json.dumps(dirs['train'])}\nval: {json.dumps(dirs['val'])}\n"
                                 f"kpt_shape: [5, 3]\nflip_idx: {FLIP}\nnames:\n  0: racket\n")
# RacketTrainer.train's settings; batch 16 fits the 16 GB GPU (the GTX 1060 takes 8); time: Kaggle cuts a run at 12 h
r = YOLO("yolo26s-pose.pt").train(data=str(OUT / "racket.yaml"), imgsz=960, epochs=40, batch=16, time=10.0,
                                  project=str(OUT / "runs"), name="racket", exist_ok=True, patience=15, fliplr=0.5,
                                  mosaic=1.0, close_mosaic=10, workers=4, plots=False, device=0)
shutil.copy(Path(r.save_dir) / "weights" / "best.pt", OUT / "racket-best.pt")
receipt = next((d / "development.json" for d in sets if d.name == "racket-own"), None)
if receipt and receipt.is_file():
    record = json.loads(receipt.read_text())
    record["sha256"] = hashlib.sha256((OUT / "racket-best.pt").read_bytes()).hexdigest()
    (OUT / "racket-best.json").write_text(json.dumps(record))
print("done:", OUT / "racket-best.pt", flush=True)
