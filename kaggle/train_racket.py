"""Racket keypoints on a Kaggle GPU (TLD-0027): make train-racket's fine-tune. make kaggle-train sends this file as a
notebook, with our latest labels, and make kaggle-status brings the weights back (TLD-0044).

By hand, on the zip make kaggle-racket builds: upload data/kaggle/racket-data.zip as a private dataset; New Notebook;
Settings: Accelerator GPU T4 (or P100), Internet on; Add Input: that dataset; paste this file into a cell; Save Version ->
Save & Run All (it keeps running with the tab closed). When it's done, download racket-best.pt and racket-best.json from the version's Output and run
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
# make kaggle-train fills this in: the labels this run must find, and the hours it may train
RUN = None
OWN = "racket-current" if RUN else "racket-own"  # the big dataset can hold an older racket-own


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}/images", recursive=True)
    return Path(hits[0]).parent if hits else None


sets = [d for d in (find("racket-yolo"), find(OWN)) if d]
assert sets and sets[0].name == "racket-yolo", "no racket-yolo/ under /kaggle/input: add the dataset (Add Input)"
print("sets:", sets, flush=True)
if RUN:
    assert len(sets) == 2, "our labels are not mounted"
    labels, counts = hashlib.sha256(), {}
    for s in ("train", "val"):
        images = sorted((sets[1] / "images" / s).glob("*.jpg"))
        counts[s] = len(images)
        for image in images:
            labels.update((sets[1] / "labels" / s / f"{image.stem}.txt").read_bytes() + b"\0")
    found = {"counts": counts, "labels": labels.hexdigest(), "receipt": json.loads((sets[1] / "development.json").read_text())}
    assert found == {k: RUN[k] for k in found}, f"not the labels this run was made for: {found}"
    print("labels checked:", counts, flush=True)
dirs = {s: [str(d / "images" / s) for d in sets if (d / "images" / s).is_dir()] for s in ("train", "val")}
(OUT / "racket.yaml").write_text(f"path: {OUT}\ntrain: {json.dumps(dirs['train'])}\nval: {json.dumps(dirs['val'])}\n"
                                 f"kpt_shape: [5, 3]\nflip_idx: {FLIP}\nnames:\n  0: racket\n")
# RacketTrainer.train's settings; batch 16 fits the 16 GB GPU (the GTX 1060 takes 8); time: Kaggle cuts a run at 12 h,
# or when the quota ends
r = YOLO("yolo26s-pose.pt").train(data=str(OUT / "racket.yaml"), imgsz=960, epochs=40, batch=16,
                                  time=RUN["hours"] if RUN else 10.0, project=str(OUT / "runs"), name="racket",
                                  exist_ok=True, patience=15, fliplr=0.5, mosaic=1.0, close_mosaic=10, workers=4, plots=False, device=0)
shutil.copy(Path(r.save_dir) / "weights" / "best.pt", OUT / "racket-best.pt")
receipt = next((d / "development.json" for d in sets if d.name == OWN), None)
if receipt and receipt.is_file():
    record = json.loads(receipt.read_text())
    record["sha256"] = hashlib.sha256((OUT / "racket-best.pt").read_bytes()).hexdigest()
    (OUT / "racket-best.json").write_text(json.dumps(record))
print("done:", OUT / "racket-best.pt", flush=True)
