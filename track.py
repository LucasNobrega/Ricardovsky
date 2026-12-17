"""Track the near player's body in a tennis video and draw a stick figure over them.

usage: python track.py input.mp4 [-o out.mp4]
Writes out.mp4 (skeleton overlay) and out.json (raw + smoothed keypoints per frame).
"""
import argparse
import json

import cv2
import numpy as np
from scipy.signal import savgol_filter
from ultralytics import YOLO

NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
         "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
LEFT, RIGHT = (255, 160, 0), (0, 140, 255)  # BGR: left side blue, right side orange


def detect(video, model_path):
    """Pose + tracking on every frame. Returns (fps, kps) with kps shaped (frames, 17, 3) = x, y, conf; NaN when absent."""
    tracks, area = {}, {}
    n = 0
    for n, r in enumerate(YOLO(model_path).track(video, stream=True, persist=True, verbose=False)):
        if r.boxes.id is None:
            continue
        for tid, box, kp in zip(r.boxes.id.int().tolist(), r.boxes.xywh.tolist(), r.keypoints.data.cpu().numpy()):
            tracks.setdefault(tid, {})[n] = kp
            area[tid] = area.get(tid, 0) + box[2] * box[3]
    fps = cv2.VideoCapture(video).get(cv2.CAP_PROP_FPS) or 30
    kps = np.full((n + 1, len(NAMES), 3), np.nan)
    if not tracks:
        return fps, kps
    # Near player from behind the baseline = the biggest person on screen, summed over time.
    # ponytail: one track id only; if the tracker swaps ids mid-video we lose the rest. Stitch tracks if that shows up.
    for i, kp in tracks[max(area, key=area.get)].items():
        kps[i] = kp
    return fps, kps


def smooth(kps, fps, conf=0.5, max_gap_s=0.25, window_s=0.15):
    """Zero-lag offline smoothing: drop low-confidence points, fill short gaps, Savitzky-Golay per joint.

    Savitzky-Golay keeps the peaks of fast motion (wrist at contact) far better than a moving average.
    window_s is the calibration knob: bigger = smoother but flattens the swing.
    """
    out = np.full(kps.shape[:2] + (2,), np.nan)
    t = np.arange(len(kps))
    window = max(5, int(window_s * fps) | 1)  # odd, at least 5 frames
    max_gap = int(max_gap_s * fps)
    for j in range(kps.shape[1]):
        ok = kps[:, j, 2] >= conf
        if ok.sum() < 2:
            continue
        # gap length at each missing frame: frames since the previous good point + frames until the next one
        prev = np.maximum.accumulate(np.where(ok, t, -1))
        nxt = np.minimum.accumulate(np.where(ok, t, len(t))[::-1])[::-1]
        fill = ok | ((prev >= 0) & (nxt < len(t)) & (nxt - prev - 1 <= max_gap))
        for c in range(2):
            out[fill, j, c] = np.interp(t[fill], t[ok], kps[ok, j, c])
        # smooth each contiguous run separately so long gaps stay gaps
        edges = np.flatnonzero(np.diff(np.r_[0, fill.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= window:
                out[a:b, j] = savgol_filter(out[a:b, j], window, 2, axis=0)
    return out


def render(video, out_path, raw, smoothed, conf=0.5):
    cap = cv2.VideoCapture(video)
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(len(smoothed)):
        ok, frame = cap.read()
        if not ok:
            break
        pts = smoothed[i]
        for a, b in SKELETON:
            if not np.isnan(pts[[a, b]]).any():
                # odd index = left joint, even = right, 0 = nose (center)
                color = LEFT if a % 2 and b % 2 else RIGHT if a and not a % 2 and not b % 2 else (255, 255, 255)
                cv2.line(frame, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), color, 3, cv2.LINE_AA)
        for x, y, c in raw[i]:  # raw detections as small dots: shows what smoothing changed
            if c >= conf:
                cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1, cv2.LINE_AA)
        writer.write(frame)
    writer.release()


def nan_to_none(a):
    return [[None if np.isnan(v).any() else [round(float(x), 2) for x in v] for v in f] for f in a]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("-o", "--out", default="out.mp4")
    p.add_argument("--model", default="yolo26m-pose.pt")
    p.add_argument("--conf", type=float, default=0.5, help="min keypoint confidence to trust")
    p.add_argument("--window", type=float, default=0.15, help="smoothing window, seconds")
    a = p.parse_args()

    fps, raw = detect(a.video, a.model)
    sm = smooth(raw, fps, a.conf, window_s=a.window)
    render(a.video, a.out, raw, sm, a.conf)
    with open(a.out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump({"fps": fps, "keypoints": NAMES, "raw": nan_to_none(raw), "smooth": nan_to_none(sm)}, f)
    found = (~np.isnan(sm[:, :, 0])).mean(axis=0)
    print(f"{len(raw)} frames, {(~np.isnan(raw[:, 0, 0])).sum()} with the player")
    print("coverage per joint:", ", ".join(f"{n} {c:.0%}" for n, c in zip(NAMES, found)))


if __name__ == "__main__":
    main()
