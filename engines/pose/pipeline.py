"""Track the near player's body in a tennis video: COCO-17 keypoints per frame, raw and smoothed.

usage: python track.py input.mp4 [-o out.json] [--render out.mp4]
Writes the keypoints file (contract v1, docs/tld/0006-body-skeleton-overlay.md); --render also burns the skeleton into a video.
"""
import argparse
import itertools
import json
import math
import os
import subprocess

import cv2
import numpy as np
import ultralytics
from scipy.signal import savgol_filter
from ultralytics import YOLO

NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
         "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
LEFT, RIGHT = (255, 160, 0), (0, 140, 255)  # BGR: left side blue, right side orange
TRACKER = "botsort.yaml"


def stitch(boxes, fps, max_wait_s=0.5, min_height=0.5, min_seed_s=1.0):
    """Follow the near player across tracker id switches and camera cuts.

    boxes: {track id: {frame: (cx, cy, w, h)}} in source pixels.
    Seed = the id with the biggest summed box area (from behind the baseline, the near player).
    When the current id ends, continue with the first id that starts within max_wait_s and whose box
    centre is within one box-width of the last box; otherwise stop (a gap beats a jump to another person).
    The same rule runs backwards from the seed's first frame, for ids that ended before the seed began.
    Edited footage cuts between shots and the player reappears elsewhere, so when a chain stops, the
    biggest id left that shares no frame with the chosen ones seeds a new chain, if its mean box height is
    at least min_height of the first seed's (the far player and ball kids are much smaller) and it lasts
    min_seed_s or more (a 1-2 frame false positive in a hole of the player's own track is not a new shot).
    Returns ({frame: id}, sorted frames where the id changed).
    """
    area = {t: sum(w * h for _, _, w, h in b.values()) for t, b in boxes.items()}
    height = {t: sum(b[3] for b in v.values()) / len(v) for t, v in boxes.items()}
    chosen, used = {}, set()

    def free(t):
        # ponytail: no frame overlap allowed, so an id switch where both boxes exist for a frame drops the later id
        return t not in used and chosen.keys().isdisjoint(boxes[t])

    def take(t):
        used.add(t)
        chosen.update(dict.fromkeys(boxes[t], t))

    first = max(area, key=area.get)
    for seed in sorted(area, key=area.get, reverse=True):
        # ponytail: the height gate is relative to the first seed; a shot zoomed far out is skipped (-> gap)
        if not free(seed) or height[seed] < min_height * height[first] or (chosen and len(boxes[seed]) < min_seed_s * fps):
            continue
        take(seed)
        for d in (1, -1):  # d = direction of time
            cur = seed
            while True:
                end = max(boxes[cur], key=lambda f: d * f)
                cx, cy, w, _ = boxes[cur][end]
                cands = []
                for t, b in boxes.items():
                    start = min(b, key=lambda f: d * f)
                    x, y = b[start][:2]
                    # ponytail: centre distance without velocity; a lunge across the gap can fail the gate (-> gap)
                    if free(t) and 0 < d * (start - end) <= max_wait_s * fps and math.hypot(x - cx, y - cy) <= w:
                        cands.append((d * start, t))
                if not cands:
                    break
                cur = min(cands)[1]
                take(cur)
    frames = sorted(chosen)
    return chosen, [f for p, f in itertools.pairwise(frames) if chosen[f] != chosen[p]]


def detect(video, model_path, fps, progress=None):
    """Pose + tracking on every frame. Returns (kps, id_switches); kps is (frames, 17, 3) = x, y, conf, NaN when absent.

    progress(frames decoded so far) is called after every frame; an exception it raises stops the run.
    """
    boxes, kp = {}, {}
    n = -1
    for n, r in enumerate(YOLO(model_path).track(video, stream=True, persist=True, tracker=TRACKER, verbose=False)):
        if progress:
            progress(n + 1)
        if r.boxes.id is None:
            continue
        for tid, box, k in zip(r.boxes.id.int().tolist(), r.boxes.xywh.tolist(), r.keypoints.data.cpu().numpy()):
            boxes.setdefault(tid, {})[n] = box
            kp[tid, n] = k
    kps = np.full((n + 1, len(NAMES), 3), np.nan)
    if not boxes:
        return kps, []
    chosen, switches = stitch(boxes, fps)
    for i, tid in chosen.items():
        kps[i] = kp[tid, i]
    return kps, switches


def smooth(kps, fps, conf=0.5, max_gap_s=0.25, window_s=0.15, polyorder=2, cuts=()):
    """Zero-lag offline smoothing: drop low-confidence points, fill short gaps, Savitzky-Golay per joint.

    cuts: frames where the tracked id changes (stitch's switches). Each segment is smoothed on its own, so
    a camera cut is never interpolated or blended across (the player is somewhere else after it).

    Savitzky-Golay keeps the peaks of fast motion (wrist at contact) far better than a moving average.
    window_s is the calibration knob: bigger = smoother but flattens the swing.
    """
    if len(cuts):
        return np.concatenate([smooth(s, fps, conf, max_gap_s, window_s, polyorder) for s in np.split(kps, cuts)])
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
                out[a:b, j] = savgol_filter(out[a:b, j], window, polyorder, axis=0)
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


def contract(video, fps, width, height, raw, smoothed, params, id_switches):
    """The keypoints file, contract v1: one entry per frame, 17 points each, null = unseen or below conf."""
    def pts(a, keep):
        return [[[round(float(v), 2) for v in p] if keep(p) else None for p in f] for f in a]
    return {"version": 1, "video": os.path.basename(video), "fps": fps, "frames": len(raw),
            "width": width, "height": height, "keypoints": NAMES, "skeleton": [list(e) for e in SKELETON],
            "params": params, "id_switches": [int(i) for i in id_switches],
            "raw": pts(raw, lambda p: p[2] >= params["conf"]),  # NaN >= conf is False
            "smooth": pts(smoothed, lambda p: not np.isnan(p).any())}


def run(video, model="yolo26m-pose.pt", conf=0.5, max_gap=0.25, window=0.15, progress=None):
    """detect -> stitch -> smooth -> contract: the one pose run behind make pose and the worker (TLD-0007).

    progress(fraction of the metadata frame count, below 1) is called after every frame.
    Returns (keypoints file as a dict, raw, smoothed, frame count in the metadata).
    """
    cap = cv2.VideoCapture(video)
    fps, meta_frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not fps > 0:
        raise ValueError(f"OpenCV can't read {os.path.basename(video)}")
    tick = progress and (lambda n: progress(min(n / max(meta_frames, 1), 0.99)))
    raw, switches = detect(video, model, fps, tick)
    sm = smooth(raw, fps, conf, max_gap, window, cuts=switches)
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], check=False, capture_output=True, text=True,
                            cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
    params = {"model": os.path.basename(model), "ultralytics": ultralytics.__version__, "tracker": TRACKER,
              "conf": conf, "max_gap_s": max_gap, "window_s": window, "polyorder": 2, "commit": commit}
    return contract(video, fps, width, height, raw, sm, params, switches), raw, sm, meta_frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("-o", "--out", default="out.json", help="keypoints JSON path")
    p.add_argument("--render", metavar="MP4", help="also write a video with the skeleton burned in")
    p.add_argument("--model", default="yolo26m-pose.pt")
    p.add_argument("--conf", type=float, default=0.5, help="min keypoint confidence to trust")
    p.add_argument("--max-gap", type=float, default=0.25, help="longest gap to fill, seconds")
    p.add_argument("--window", type=float, default=0.15, help="smoothing window, seconds")
    a = p.parse_args()

    doc, raw, sm, meta_frames = run(a.video, a.model, a.conf, a.max_gap, a.window)
    with open(a.out, "w") as f:
        json.dump(doc, f)
    if a.render:
        render(a.video, a.render, raw, sm, a.conf)

    fps, switches = doc["fps"], doc["id_switches"]
    print(f"{len(raw)} frames decoded ({meta_frames} in metadata), {fps:.3f} fps, "
          f"{(~np.isnan(raw[:, 0, 0])).sum()} with the player -> {a.out}")
    if len(raw) != meta_frames:
        print("WARNING: decoded frame count != metadata; the overlay may drift")
    print(f"id switches: {len(switches)}", switches)
    found = (~np.isnan(sm[:, :, 0])).mean(axis=0)
    print("coverage per joint:", ", ".join(f"{n} {c:.0%}" for n, c in zip(NAMES, found)))


if __name__ == "__main__":
    main()
