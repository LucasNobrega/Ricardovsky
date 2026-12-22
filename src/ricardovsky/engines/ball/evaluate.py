"""A ball net on RacketVision's human labels (TLD-0011, TLD-0045), for make eval-ball. On each labelled frame the net's
biggest blob is its answer, right within 4 px of the label on the net's 512 x 288 picture (15 px at 1080p). The labels,
the clips and the net's inputs here also feed the training (train.py). OpenCV, numpy; torch through tracknet_model."""
import argparse
import csv
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from ricardovsky.engines.ball.track import TrackParams
from ricardovsky.engines.ball.tracknet import (
    Background,
    H,
    TrackNetParams,
    TrackNetV3Detector,
    W,
)
from ricardovsky.engines.between import between
from ricardovsky.engines.racket.train import RacketTrainer

RV = "data/datasets/racketvision/tennis"
NEAR = 4.0  # px on the net's picture
BATCH = 8


def clips(rv, split, n=None):
    """[(match, rally)] of a split of RacketVision's own (no match is in two of them), the first n."""
    return [tuple(c) for c in json.loads((Path(rv) / "info" / f"{split}.json").read_text())][:n]


def fetch(rv, splits, n=None):
    """The videos and the ball labels of these splits, at the pinned revision, what is missing only (all: 1.8 GB)."""
    get = RacketTrainer(rv, rv).get
    for split in splits:
        get(f"info/{split}.json")
    names = [name for split in splits for m, r in clips(rv, split, n)
             for name in (f"videos/{m}_{r}.mp4", f"all/{m}/csv/{r}_ball.csv")]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, names))


def video(rv, clip):
    return cv2.VideoCapture(str(Path(rv) / "videos" / "{}_{}.mp4".format(*clip)))


def labels(rv, clip):
    """{frame: (x, y) of the ball on the net's picture, None where it is not visible}: about one frame in 6 to 12."""
    cap = video(rv, clip)
    sx, sy = W / cap.get(cv2.CAP_PROP_FRAME_WIDTH), H / cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    with open(Path(rv) / "all" / clip[0] / "csv" / f"{clip[1]}_ball.csv", newline="") as f:
        return {int(r["Frame"]): (float(r["X"]) * sx, float(r["Y"]) * sy) if int(r["Visibility"]) else None
                for r in csv.DictReader(f)}


def inputs(rv, clip, frames, dev="cpu"):
    """(frame, the net's input) for these frames, exactly as the detector makes it."""
    cap, want = video(rv, clip), set(frames)
    bg = Background(cap.get(cv2.CAP_PROP_FPS) or 25.0, dev)
    for i in range(max(want) + 1):
        ok, frame = cap.read()
        if not ok:
            break
        x = bg.input(i, cv2.resize(frame, (W, H)), False)
        if i in want:
            yield i, x
    cap.release()


def batches(items, n=BATCH):
    items = iter(items)
    while group := list(islice(items, n)):
        yield group


def answer(hm):
    """The biggest blob's centre, or None."""
    top = TrackNetV3Detector.peaks(hm, TrackNetParams.thr, most=1)
    return top[0][:2] if top else None


def near(a, b):
    return a is not None and b is not None and math.dist(a, b) <= NEAR


def score(pairs):
    """Precision, recall and F1 of [(answer or None, label or None)]."""
    right = sum(near(a, b) for a, b in pairs)
    said, seen = sum(a is not None for a, _ in pairs), sum(b is not None for _, b in pairs)
    return {"f1": 2 * right / max(said + seen, 1), "precision": right / max(said, 1), "recall": right / max(seen, 1),
            "right": right, "answers": said, "visible": seen, "frames": len(pairs)}


def halfway(got, frame, fps):
    """The ball on a frame that was not measured (TLD-0040): halfway between the frames before and after, or None."""
    nan = (np.nan, np.nan)
    reach = TrackParams.max_speed * W * 2 / fps
    row = between([got.get(frame - 1) or nan, nan, got.get(frame + 1) or nan], 2,
                  same=lambda a, b: np.linalg.norm(b - a, axis=1) <= reach)[1]
    return None if np.isnan(row).any() else tuple(row)


def evaluate(rv, weights, split="test", n=None, skipped=False):
    """The score of these weights on a split, with the net's ms per frame. skipped: each labelled frame estimated from
    its two neighbours, as on the frames the pipeline does not measure."""
    from ricardovsky.engines.ball import tracknet_model

    model, dev = tracknet_model.load(weights)
    pairs, spent, asked = [], 0.0, 0
    for clip in clips(rv, split, n):
        truth, got = labels(rv, clip), {}
        want = {f + d for f in truth for d in (-1, 1)} if skipped else truth
        for group in batches(inputs(rv, clip, want, dev)):
            t0 = time.perf_counter()
            hms = tracknet_model.heatmaps(model, [x for _, x in group])
            spent, asked = spent + time.perf_counter() - t0, asked + len(group)
            got.update({f: answer(hm) for (f, _), hm in zip(group, hms)})
        fps = video(rv, clip).get(cv2.CAP_PROP_FPS) or 25.0
        pairs += [(halfway(got, f, fps) if skipped else got.get(f), xy) for f, xy in truth.items()]
    return {**score(pairs), "ms": 1000 * spent / max(asked, 1), "device": str(dev)}


def main(args=None, rv=RV, models="data/models"):
    p = argparse.ArgumentParser(prog="eval-ball", description="A ball net's F1 on RacketVision's labelled clips (TLD-0045)")
    p.add_argument("--weights", help="a file in data/models, or a path (default: RacketVision's, the net of today)")
    p.add_argument("--split", choices=("test", "val"), default="test", help="test: the 43 clips no training has seen")
    p.add_argument("--clips", type=int, help="only the first N clips")
    p.add_argument("--skipped", action="store_true", help="score the frames between two measured ones (TLD-0040)")
    p.add_argument("--rv", default=rv, help=f"RacketVision's tennis/ dir (default: {rv})")
    p.add_argument("--models", default=models, help=f"the weights' folder (default: {models})")
    a = p.parse_args(args)
    fetch(a.rv, [a.split], a.clips)
    weights = TrackNetV3Detector(TrackNetParams(weights=a.weights or "")).weights(Path(a.models))
    r = evaluate(a.rv, weights, a.split, a.clips, a.skipped)
    print(f"{weights.name}, {a.split}{', skipped frames' if a.skipped else ''}: F1 {r['f1']:.3f}, precision {r['precision']:.3f}, "
          f"recall {r['recall']:.3f} ({r['right']} right of {r['answers']} answers, {r['visible']} visible, "
          f"{r['frames']} frames); {r['ms']:.0f} ms per frame in the net on {r['device']}")
    return r


if __name__ == "__main__":
    main()
