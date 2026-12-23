"""Racket keypoints (TLD-0011): fine-tune YOLO26-pose on RacketVision's tennis rackets (Dong et al., AAAI 2026;
dataset MIT). RacketVision ships videos and COCO labels, not frames: prepare() decodes the labelled frames to a YOLO
pose dataset, train() fine-tunes, pck() scores a model on a specified split; fetch() downloads what is missing.
RacketTrainer runs them for make train-racket (python -m ricardovsky.worker train-racket). TLD-0027: RacketExport writes
the owner's labels (the Training data page) as a second dataset, split by video; both train the model, and better()
and promote() keep it only if it does better on validation. ultralytics, OpenCV, numpy."""
import hashlib
import json
import random
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ricardovsky.domain.labelling import TASKS
from ricardovsky.domain.splits import racket_split

KEYPOINTS = TASKS["racket"].points  # RacketVision's order: head tip, head base, butt, head sides (TLD-0026 labels them so)
FLIP = [0, 1, 2, 4, 3]  # a mirrored image swaps the head's left and right
RACKET = 2  # RacketVision's category id for tennis_racket
WIDTH = 1280  # frames are stored at 1280 px wide: our videos are 720p, and 1080p frames would double the disk


DATASET = ("https://huggingface.co/datasets/linfeng302/RacketVision/resolve/"
           "85157ca21faa2abca96d837dd2b963738029bcc8/tennis/")  # pinned revision


class RacketTrainer:
    """RacketVision's tennis set (rv: its tennis/ dir) -> a YOLO pose set (out) -> fine-tuned weights and their PCK."""

    def __init__(self, rv, out):
        self.rv, self.out = Path(rv), Path(out)

    def fetch(self):
        """The tennis labels and the train and test clips, skipping what is there (~1.8 GB)."""
        for rel in ["info/train.json", "info/test.json", "info/train_coco.json", "info/test_coco.json"]:
            self.get(rel)
        clips = [c for split in ("train", "test") for c in json.loads((self.rv / "info" / f"{split}.json").read_text())]
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda c: self.get(f"videos/{c[0]}_{c[1]}.mp4"), clips))

    def get(self, rel):
        path = self.rv / rel
        if path.is_file() and path.stat().st_size:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(DATASET + rel, part)
        part.replace(path)

    def prepare(self, val_share=0.1, seed=0):
        """out/images|labels/train|val|test and out/data.yaml from info/*_coco.json and videos/<match>_<rally>.mp4; val
        is a share of the train clips, held out by clip. Returns image counts per split."""
        counts = {}
        for coco_name, splits in (("train_coco.json", ("train", "val")), ("test_coco.json", ("test",))):
            by_clip = self.clips(json.loads((self.rv / "info" / coco_name).read_text()))
            clips = sorted(by_clip)
            held = set(random.Random(seed).sample(clips, round(len(clips) * val_share))) if len(splits) == 2 else set()
            for clip in clips:
                split = splits[-1] if clip in held or len(splits) == 1 else splits[0]
                counts[split] = counts.get(split, 0) + self.write_clip(split, clip, sorted(by_clip[clip], key=lambda x: x[0]))
        (self.out / "data.yaml").write_text(f"path: {self.out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                            f"kpt_shape: [5, 3]\nflip_idx: {FLIP}\nnames:\n  0: racket\n")
        return counts

    @staticmethod
    def clips(coco):
        """"match172/000" -> [(frame, image, its racket annotations)], the frames with a racket label only."""
        per_image, by_clip = {}, {}
        for a in coco["annotations"]:
            if a["category_id"] == RACKET:
                per_image.setdefault(a["image_id"], []).append(a)
        for im in coco["images"]:
            match, _, rally, name = im["file_name"].split("/")
            if im["id"] in per_image:  # frames labelled for the ball only still show rackets: not negatives
                by_clip.setdefault(f"{match}/{rally}", []).append((int(Path(name).stem), im, per_image[im["id"]]))
        return by_clip

    def write_clip(self, split, clip, frames):
        """The clip's racket-labelled frames as JPEGs and YOLO pose labels."""
        match, rally = clip.split("/")
        cap = cv2.VideoCapture(str(self.rv / "videos" / f"{match}_{rally}.mp4"))
        want, i, n = {f: (im, anns) for f, im, anns in frames}, 0, 0
        (self.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (self.out / "labels" / split).mkdir(parents=True, exist_ok=True)
        while want and i <= max(want):
            ok, frame = cap.read()
            if not ok:
                break
            if i in want:
                self.write_frame(split, f"{match}_{rally}_{i:04d}", frame, *want.pop(i))
                n += 1
            i += 1
        cap.release()
        return n

    def write_frame(self, split, stem, frame, im, anns):
        small = cv2.resize(frame, (WIDTH, round(frame.shape[0] * WIDTH / frame.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(self.out / "images" / split / f"{stem}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (self.out / "labels" / split / f"{stem}.txt").write_text("".join(self.label(a, im["width"], im["height"]) for a in anns))

    @staticmethod
    def label(a, w, h):
        """One YOLO pose line: class, box centre and size, then x y v per keypoint, all normalised to the image."""
        x, y, bw, bh = a["bbox"]
        kp = np.array(a["keypoints"], float).reshape(5, 3)
        kp[:, 0] /= w
        kp[:, 1] /= h
        kp[kp[:, 2] == 0, :2] = 0
        box = f"{(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"
        return f"0 {box} " + " ".join(f"{kx:.6f} {ky:.6f} {int(v)}" for kx, ky, v in kp) + "\n"

    def train(self, model="yolo26s-pose.pt", imgsz=960, epochs=40, batch=8, hours=8.0, project="data/models/racket-runs",
              data=None):
        """Fine-tune on the GTX 1060 (6 GB: imgsz 960, batch 8), stopping after hours at most (the learning-rate
        schedule fits itself to that). data: a data.yaml (default: RacketVision's; both_yaml() for ours too). Returns the
        best weights' path."""
        from ultralytics import YOLO
        r = YOLO(model).train(data=str(data or self.out / "data.yaml"), imgsz=imgsz, epochs=epochs, batch=batch,
                              project=str(Path(project).resolve()), name="racket", time=hours,
                              exist_ok=True, patience=15, fliplr=0.5, mosaic=1.0, close_mosaic=10, workers=4, plots=False)
        return Path(r.save_dir) / "weights" / "best.pt"

    def pck(self, weights, split="test", alpha=0.1, imgsz=960, root=None, diagnostics=None):
        """Keypoint accuracy on a split of a YOLO pose set (root, default RacketVision's): for each labelled racket, the
        predicted racket with the best box IoU (>= 0.5); a keypoint is right within alpha x the longer side of its box.
        Returns (pck, per-keypoint pck, box recall, n). diagnostics: the failure counts, and the pck of each recording."""
        from ultralytics import YOLO
        root, model, score = Path(root or self.out), YOLO(str(weights)), Pck(alpha)
        failures = FailureCounts(alpha) if diagnostics is not None else None
        clips = {}
        for img in sorted((root / "images" / split).glob("*.jpg")):
            lines = (root / "labels" / split / f"{img.stem}.txt").read_text().split("\n")
            gts = [np.array(ln.split()[1:], float) for ln in lines if ln.strip()]
            if gts or failures:
                prediction = model.predict(str(img), imgsz=imgsz, verbose=False, conf=0.25)[0]
                score.add(prediction, gts)
                clips.setdefault(img.stem.rpartition("_")[0], Pck(alpha)).add(prediction, gts)  # <recording>_<frame>
                if failures:
                    failures.add(prediction, gts)
        if failures:
            diagnostics.update(failures.rows, recordings=[c.result()[0] for c in clips.values() if c.seen.any()])
        return score.result()


def data_yaml(root, train, val, test=None):
    """A YOLO pose data.yaml for the racket's 5 keypoints; train, val (and test): a dir or a list of dirs."""
    lines = [f"path: {Path(root).resolve()}", f"train: {json.dumps(train)}", f"val: {json.dumps(val)}"]
    lines += [f"test: {json.dumps(test)}"] if test else []
    return "\n".join(lines) + f"\nkpt_shape: [5, 3]\nflip_idx: {FLIP}\nnames:\n  0: racket\n"


def both_yaml(sets, out):
    """A data.yaml training on several YOLO pose sets at once (RacketVision's and ours): their train and val dirs."""
    dirs = {split: [str((Path(r) / "images" / split).resolve()) for r in sets if (Path(r) / "images" / split).is_dir()]
            for split in ("train", "val")}
    Path(out).write_text(data_yaml(Path(out).parent, dirs["train"], dirs["val"]))
    return Path(out)


class RacketExport:
    """Our racket labels (TLD-0026's labels table) as a YOLO pose set, split by video: a video's frames never cross
    splits, and a video keeps its split as labels grow, so the test set only gains frames."""

    def __init__(self, video_path, test=(), assignment=None, split_hash=None):
        self.assignment, self.split_hash = assignment, split_hash
        self.video_path, self.test = video_path, set(test)  # fn(filename) -> Path; the owner's test videos

    def split(self, filename):
        """test: the owner's test videos, else ~20 % of the videos by a stable hash of the name; val: ~10 % of the rest."""
        if self.assignment is not None:
            return self.assignment[filename]
        return racket_split(filename, self.test)

    def write(self, rows, out):
        """rows: the done frames [{filename, frame, objects}]; out is rewritten whole. Frames decoded with OpenCV as the
        page shows them, at most WIDTH px wide; a frame with nothing in it gets an empty label file (a negative); a null
        point, or one outside the picture (v 0), is 0 0 0 (left out of the keypoint loss). Returns the manifest (also out/manifest.json)."""
        out = Path(out)
        if out.exists():
            shutil.rmtree(out)
        videos, digest, development = {}, hashlib.sha256(), hashlib.sha256()
        for r in sorted(rows, key=lambda r: (r["filename"], r["frame"])):
            v = videos.setdefault(r["filename"], {"split": self.split(r["filename"]), "frames": 0, "objects": 0, "missing": 0})
            img = self.decode(r["filename"], r["frame"])
            if img is None:
                v["missing"] += 1
                continue
            h, w = img.shape[:2]
            if w > WIDTH:
                img = cv2.resize(img, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
            stem, text = f"{Path(r['filename']).stem}_{r['frame']:06d}", "".join(self.label(o, w, h) for o in r["objects"])
            for kind in ("images", "labels"):
                (out / kind / v["split"]).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "images" / v["split"] / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out / "labels" / v["split"] / f"{stem}.txt").write_text(text)
            item = f"{v['split']}:{r['filename']}:{stem}\n{text}".encode()
            digest.update(item)
            if v["split"] != "test":
                development.update(item)
            v["frames"] += 1
            v["objects"] += len(r["objects"])
        splits = ("train", "val", "test")
        manifest = {"frames": {s: sum(v["frames"] for v in videos.values() if v["split"] == s) for s in splits},
                    "objects": {s: sum(v["objects"] for v in videos.values() if v["split"] == s) for s in splits},
                    "videos": videos, "hash": digest.hexdigest(), "split_hash": self.split_hash}
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
        # Kaggle needs the partition and development labels fingerprint, never the list of reserved filenames.
        receipt = {"split_hash": self.split_hash, "development": development.hexdigest()}
        (out / "development.json").write_text(json.dumps(receipt))
        has = [s for s in splits if (out / "images" / s).is_dir()]
        (out / "data.yaml").write_text(data_yaml(out, "images/train", "images/val", "images/test" if "test" in has else None))
        return manifest

    def decode(self, filename, frame):
        """The frame as the Training data page showed it (OpenCV, a seek to the frame), or None."""
        cap = cv2.VideoCapture(str(self.video_path(filename)))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, img = cap.read()
        finally:
            cap.release()
        return img if ok else None

    @staticmethod
    def label(o, w, h):
        """One YOLO pose line from a label object (source pixels): class, box centre and size, then x y v per point."""
        x0, y0, x1, y1 = o["box"]
        box = f"{(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
        pts = " ".join("0 0 0" if p is None or not p[2] else f"{p[0] / w:.6f} {p[1] / h:.6f} {int(p[2])}" for p in o["points"])
        return f"0 {box} {pts}\n"


def better(new, current, min_test):
    """(promote the new model?, why): our validation set decides once it has min_test rackets, else RacketVision's. new and
    current: {validation set: {pck, rackets, ...}}; current None: there is no model yet."""
    if not any(row["rackets"] for row in new.values()):
        return False, "no validation rackets"
    if current is None:
        return True, "no current model"
    key = "own" if new.get("own", {}).get("rackets", 0) >= min_test and "own" in current else "racketvision"
    n, c = new[key]["pck"], current[key]["pck"]
    return n > c, f"{key} validation PCK@0.1 {n:.3f} against the current model's {c:.3f}"


def training(weights):
    """How these weights were trained, read from the ultralytics checkpoint itself, so a Kaggle run records its own
    settings: base, image size, batch, epochs run and hours."""
    import torch
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    args, res = ck.get("train_args") or {}, ck.get("train_results") or {}
    return {"base": args.get("model"), "imgsz": args.get("imgsz"), "batch": args.get("batch"),
            "epochs": len(res.get("epoch") or []) or None, "hours": round(res["time"][-1] / 3600, 2) if res.get("time") else None}


def promote(models, file, best, record):
    """The new weights and their record in place of the current ones, which stay as .prev.pt and .prev.json."""
    out = Path(models) / file
    if out.is_file():
        out.replace(out.with_suffix(".prev.pt"))
        if out.with_suffix(".json").is_file():
            out.with_suffix(".json").replace(out.with_suffix(".prev.json"))
    shutil.copy(best, out)
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    return out


class Pck:
    """PCK counts over the images of a split."""

    def __init__(self, alpha):
        self.alpha, self.right, self.seen, self.found, self.total = alpha, np.zeros(5), np.zeros(5), 0, 0

    def add(self, r, gts):
        """One image: its prediction r and its labels (YOLO pose rows, normalised)."""
        h, w = r.orig_shape
        boxes = r.boxes.xywh.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        kps = r.keypoints.xy.cpu().numpy() if len(r.boxes) else np.zeros((0, 5, 2))
        for g in gts:
            self.total += 1
            gb, gk = g[:4] * [w, h, w, h], g[4:].reshape(5, 3) * [w, h, 1]
            iou = [box_iou(gb, b) for b in boxes]
            vis = gk[:, 2] > 0
            self.seen += vis
            if not iou or max(iou) < 0.5:
                continue
            self.found += 1
            k = kps[int(np.argmax(iou))]
            self.right += (np.hypot(*(k - gk[:, :2]).T) <= self.alpha * max(gb[2], gb[3])) & vis

    def result(self):
        per = self.right / np.maximum(self.seen, 1)
        return (float(self.right.sum() / max(self.seen.sum(), 1)), dict(zip(KEYPOINTS, per.round(3).tolist())),
                self.found / max(self.total, 1), self.total)


def box_iou(a, b):
    """IoU of two (cx, cy, w, h) boxes."""
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


class FailureCounts:
    """Additional one-to-one diagnostics. Keep historical PCK and promotion semantics unchanged."""

    def __init__(self, alpha):
        self.alpha = alpha
        self.rows = {k: [0, 0] for k in ("small", "medium", "large", "visible", "hidden", "low", "mid", "high")}

    def count(self, key, correct, total=1):
        self.rows[key][0] += int(correct)
        self.rows[key][1] += int(total)

    def add(self, result, truth):
        h, w = result.orig_shape
        boxes = result.boxes.xywh.cpu().numpy()
        labels = [g[:4] * [w, h, w, h] for g in truth]
        pairs = sorted(((box_iou(a, b), i, j) for i, a in enumerate(labels) for j, b in enumerate(boxes)), reverse=True)
        matched, used = {}, set()
        for overlap, i, j in pairs:
            if overlap >= 0.5 and i not in matched and j not in used:
                matched[i] = j
                used.add(j)
        for j, confidence in enumerate(result.boxes.conf.cpu().numpy()):
            self.count("low" if confidence < .5 else "mid" if confidence < .8 else "high", j in used)
        points = result.keypoints.xy.cpu().numpy() if used else None
        for i, label in enumerate(labels):
            self.racket(max(label[2:]), truth[i][4:].reshape(5, 3) * [w, h, 1],
                        points[matched[i]] if i in matched else None)

    def racket(self, size, points, prediction):
        self.count("small" if size < 64 else "medium" if size < 128 else "large", prediction is not None)
        right = np.zeros(5, dtype=bool) if prediction is None else (
            np.linalg.norm(prediction - points[:, :2], axis=1) <= self.alpha * size)
        for visibility, key in ((1, "hidden"), (2, "visible")):
            mask = points[:, 2] == visibility
            self.count(key, (right & mask).sum(), mask.sum())
