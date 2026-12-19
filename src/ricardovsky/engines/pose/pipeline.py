"""The pose run: detect -> stitch -> smooth -> contract. Video path + explicit params in, contract v1 dict out;
no DB, no data/ layout. Its two callers are the worker's job loop and its one-shot CLI (python -m ricardovsky.worker pose)."""
import os
import subprocess
from dataclasses import asdict

import cv2
import numpy as np

from ricardovsky.engines.pose.contract import NAMES, contract
from ricardovsky.engines.pose.detect import VERSION, detect
from ricardovsky.engines.pose.params import PoseParams
from ricardovsky.engines.pose.smooth import smooth
from ricardovsky.engines.pose.stitch import stitch


def run(video, params=None, progress=None):
    """progress(fraction of the metadata frame count, below 1) is called after every frame.
    Returns (keypoints file as a dict, raw (frames, 17, 3), smoothed (frames, 17, 2), frame count in the metadata).
    """
    cap = cv2.VideoCapture(video)
    fps, meta_frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not fps > 0:
        raise ValueError(f"OpenCV can't read {os.path.basename(video)}")
    tick = progress and (lambda n: progress(min(n / max(meta_frames, 1), 0.99)))
    p = params or PoseParams()
    boxes, kp, frames = detect(video, p.model, p.tracker, tick)
    raw, switches = np.full((frames, len(NAMES), 3), np.nan), []  # NaN when the player is absent
    if boxes:
        chosen, switches = stitch(boxes, fps, p.max_wait_s, p.min_height, p.min_seed_s, p.max_overlap_s)
        for i, tid in chosen.items():
            raw[i] = kp[tid, i]
    sm = smooth(raw, fps, p.conf, p.max_gap_s, p.window_s, p.polyorder, cuts=switches)
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], check=False, capture_output=True, text=True,
                            cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
    record = {**asdict(p), "model": os.path.basename(p.model), "ultralytics": VERSION, "commit": commit}
    return contract(video, fps, width, height, raw, sm, record, switches), raw, sm, meta_frames
