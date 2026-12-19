"""Racket keypoints (TLD-0011): fine-tune YOLO26-pose on RacketVision's tennis rackets (Dong et al., AAAI 2026;
dataset MIT). RacketVision ships videos and COCO labels, not frames: prepare() decodes the labelled frames to a YOLO
pose dataset, train() fine-tunes, pck() scores a model on the test split; fetch() downloads what is missing.
ultralytics, OpenCV, numpy."""
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

KEYPOINTS = ("top", "bottom", "handle", "left", "right")  # RacketVision's order: head tip, head base, butt, head sides
FLIP = [0, 1, 2, 4, 3]  # a mirrored image swaps the head's left and right
RACKET = 2  # RacketVision's category id for tennis_racket
WIDTH = 1280  # frames are stored at 1280 px wide: our videos are 720p, and 1080p frames would double the disk


DATASET = ("https://huggingface.co/datasets/linfeng302/RacketVision/resolve/"
           "85157ca21faa2abca96d837dd2b963738029bcc8/tennis/")  # pinned revision


def fetch(rv):
    """RacketVision's tennis labels and the train and test clips into rv (tennis/), skipping what is there (~1.8 GB)."""
    rv = Path(rv)
    info = ["info/train.json", "info/test.json", "info/train_coco.json", "info/test_coco.json"]
    for rel in info:
        get(rv, rel)
    clips = [c for split in ("train", "test") for c in json.loads((rv / "info" / f"{split}.json").read_text())]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda c: get(rv, f"videos/{c[0]}_{c[1]}.mp4"), clips))


def get(rv, rel):
    path = rv / rel
    if path.is_file() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(DATASET + rel, part)
    part.replace(path)


def prepare(rv, out, val_share=0.1, seed=0):
    """rv: RacketVision's tennis/ dir (info/*_coco.json, videos/<match>_<rally>.mp4). Writes out/images|labels/
    train|val|test and out/data.yaml; val is a share of the train clips, held out by clip. Returns image counts."""
    rv, out = Path(rv), Path(out)
    counts = {}
    for coco_name, splits in (("train_coco.json", ("train", "val")), ("test_coco.json", ("test",))):
        coco = json.loads((rv / "info" / coco_name).read_text())
        per_image = {}
        for a in coco["annotations"]:
            if a["category_id"] == RACKET:
                per_image.setdefault(a["image_id"], []).append(a)
        by_clip = {}  # "match172/000" -> [(frame, image, annotations)]
        for im in coco["images"]:
            match, _, rally, name = im["file_name"].split("/")
            if im["id"] in per_image:  # frames labelled for the ball only still show rackets: not negatives
                by_clip.setdefault(f"{match}/{rally}", []).append((int(Path(name).stem), im, per_image[im["id"]]))
        clips = sorted(by_clip)
        held = set(random.Random(seed).sample(clips, round(len(clips) * val_share))) if len(splits) == 2 else set()
        for clip in clips:
            split = splits[-1] if clip in held or len(splits) == 1 else splits[0]
            counts[split] = counts.get(split, 0) + write_clip(rv, out, split, clip, sorted(by_clip[clip], key=lambda x: x[0]))
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   f"kpt_shape: [5, 3]\nflip_idx: {FLIP}\nnames:\n  0: racket\n")
    return counts


def write_clip(rv, out, split, clip, frames):
    """The clip's racket-labelled frames as JPEGs and YOLO pose labels."""
    match, rally = clip.split("/")
    cap = cv2.VideoCapture(str(rv / "videos" / f"{match}_{rally}.mp4"))
    want, i, n = {f: (im, anns) for f, im, anns in frames}, 0, 0
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    while want and i <= max(want):
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            im, anns = want.pop(i)
            stem = f"{match}_{rally}_{i:04d}"
            small = cv2.resize(frame, (WIDTH, round(frame.shape[0] * WIDTH / frame.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out / "labels" / split / f"{stem}.txt").write_text("".join(label(a, im["width"], im["height"]) for a in anns))
            n += 1
        i += 1
    cap.release()
    return n


def label(a, w, h):
    """One YOLO pose line: class, box centre and size, then x y v per keypoint, all normalised to the image."""
    x, y, bw, bh = a["bbox"]
    kp = np.array(a["keypoints"], float).reshape(5, 3)
    kp[:, 0] /= w
    kp[:, 1] /= h
    kp[kp[:, 2] == 0, :2] = 0
    box = f"{(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"
    return f"0 {box} " + " ".join(f"{kx:.6f} {ky:.6f} {int(v)}" for kx, ky, v in kp) + "\n"


def train(data_yaml, model="yolo26s-pose.pt", imgsz=960, epochs=40, batch=8, hours=8.0, project="data/models/racket-runs"):
    """Fine-tune on the GTX 1060 (6 GB: imgsz 960, batch 8), stopping after hours at most (the learning-rate
    schedule fits itself to that). Returns the best weights' path."""
    from ultralytics import YOLO
    r = YOLO(model).train(data=str(data_yaml), imgsz=imgsz, epochs=epochs, batch=batch, project=str(Path(project).resolve()),
                          name="racket", time=hours,
                          exist_ok=True, patience=15, fliplr=0.5, mosaic=1.0, close_mosaic=10, workers=4, plots=False)
    return Path(r.save_dir) / "weights" / "best.pt"


def pck(weights, data_dir, split="test", alpha=0.1, imgsz=960):
    """Keypoint accuracy on a split: for each labelled racket, the predicted racket with the best box IoU (>= 0.5); a
    keypoint is right within alpha x the longer side of its box. Returns (pck, per-keypoint pck, box recall, n)."""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    right, seen, found, total = np.zeros(5), np.zeros(5), 0, 0
    for img in sorted((Path(data_dir) / "images" / split).glob("*.jpg")):
        lines = (Path(data_dir) / "labels" / split / f"{img.stem}.txt").read_text().split("\n")
        gts = [np.array(ln.split()[1:], float) for ln in lines if ln.strip()]
        if not gts:
            continue
        r = model.predict(str(img), imgsz=imgsz, verbose=False, conf=0.25)[0]
        h, w = r.orig_shape
        boxes = r.boxes.xywh.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        kps = r.keypoints.xy.cpu().numpy() if len(r.boxes) else np.zeros((0, 5, 2))
        for g in gts:
            total += 1
            gb = g[:4] * [w, h, w, h]
            gk = g[4:].reshape(5, 3) * [w, h, 1]
            iou = [box_iou(gb, b) for b in boxes]
            if not iou or max(iou) < 0.5:
                seen += gk[:, 2] > 0
                continue
            found += 1
            k = kps[int(np.argmax(iou))]
            vis = gk[:, 2] > 0
            ok = np.hypot(*(k - gk[:, :2]).T) <= alpha * max(gb[2], gb[3])
            right += ok & vis
            seen += vis
    per = right / np.maximum(seen, 1)
    return float(right.sum() / max(seen.sum(), 1)), dict(zip(KEYPOINTS, per.round(3).tolist())), found / max(total, 1), total


def box_iou(a, b):
    """IoU of two (cx, cy, w, h) boxes."""
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)
