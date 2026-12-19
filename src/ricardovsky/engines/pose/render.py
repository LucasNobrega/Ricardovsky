"""Debug output: the skeleton burned into a copy of the video (python -m ricardovsky.worker pose ... --render out.mp4)."""
import cv2
import numpy as np

from ricardovsky.engines.pose.contract import SKELETON

LEFT, RIGHT = (255, 160, 0), (0, 140, 255)  # BGR: left side blue, right side orange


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
