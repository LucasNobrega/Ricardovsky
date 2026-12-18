"""The pose run: detect -> stitch -> smooth -> contract. Video path + explicit params in, contract v1 dict out;
no DB, no data/ layout. Its two callers are the worker's job loop and its one-shot CLI (python -m worker pose)."""
import os
import subprocess

import cv2
import numpy as np

from engines.pose.contract import NAMES, contract
from engines.pose.detect import TRACKER, VERSION, detect
from engines.pose.smooth import smooth
from engines.pose.stitch import stitch


def run(video, model="yolo26m-pose.pt", conf=0.5, max_gap=0.25, window=0.15, progress=None):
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
    boxes, kp, frames = detect(video, model, tick)
    raw, switches = np.full((frames, len(NAMES), 3), np.nan), []  # NaN when the player is absent
    if boxes:
        chosen, switches = stitch(boxes, fps)
        for i, tid in chosen.items():
            raw[i] = kp[tid, i]
    sm = smooth(raw, fps, conf, max_gap, window, cuts=switches)
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], check=False, capture_output=True, text=True,
                            cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
    params = {"model": os.path.basename(model), "ultralytics": VERSION, "tracker": TRACKER,
              "conf": conf, "max_gap_s": max_gap, "window_s": window, "polyorder": 2, "commit": commit}
    return contract(video, fps, width, height, raw, sm, params, switches), raw, sm, meta_frames
