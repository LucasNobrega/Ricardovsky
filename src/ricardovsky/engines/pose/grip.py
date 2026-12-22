"""Near player's hand joints, in source pixels. Keep the COCO body track intact."""
import hashlib
import logging
import os
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from math import dist
from pathlib import Path
from queue import SimpleQueue
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

THREADS = max(1, min(4, (os.cpu_count() or 2) // 2))  # landmarkers side by side: each uses one core
WRIST = {"left": 9, "right": 10}
URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def weights(models):
    path = models / "hand_landmarker.task"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256:
        return path
    models.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Hand landmark model checksum mismatch")
    with NamedTemporaryFile(dir=models, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)
    return path


def torso(joints, w):
    for i in (w, 19 - w):
        if joints[i - 4] and joints[i + 2]:
            return dist(joints[i - 4], joints[i + 2])
    return 0


def associate(hands, joints, width, height):
    """Match by wrist proximity in the original frame, independent of camera mirroring."""
    wrists = {s: joints[w] for s, w in WRIST.items() if joints[w]}
    if not wrists:
        return {}
    best = {}
    for h in hands:
        side = min(wrists, key=lambda s: dist(h[0], wrists[s]))
        w, wrist = WRIST[side], wrists[side]
        size, error = torso(joints, w), dist(h[0], wrist)
        if size < 55 or any(dist(h[0], p) - error < .04 * size for key, p in wrists.items() if key != side):
            continue
        grip = h[[5, 9, 13, 17]].mean(axis=0)  # four knuckles at the base of the fingers
        if error > .30 * size or dist(grip, wrist) > .35 * size:
            continue
        elbow = joints[w - 2]
        if elbow and dist(grip, elbow) < dist(wrist, elbow) - .12 * size:
            continue
        if 0 <= grip[0] < width and 0 <= grip[1] < height and (side not in best or error < best[side][0]):
            best[side] = error, grip
    if len(best) == 2:
        # The same hand in overlapping crops can straddle the wrist assignment boundary.
        radius = .06 * torso(joints, 10)
        if dist(best["left"][1], best["right"][1]) < radius:
            del best[max(best, key=lambda side: best[side][0])]
    return {s: g.round(2).tolist() for s, (_, g) in best.items()}


def crops(joints, width, height):
    windows = []
    for w in WRIST.values():
        size = torso(joints, w)
        if not joints[w] or size < 55:
            continue
        r = min(round(np.clip(size * .75, 120, 280)), width // 2, height // 2)
        x, y = np.clip(np.rint(np.subtract(joints[w], r)).astype(int), 0, [width - 2*r, height - 2*r])
        if (x, y, 2*r) not in windows:
            windows.append((x, y, 2*r))
    return windows


class GripEstimator:
    def __init__(self, models):
        self.models = models

    def model(self):
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        options = vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(weights(self.models))),
                                               num_hands=2, min_hand_detection_confidence=.3,
                                               min_hand_presence_confidence=.4)
        return mp, vision.HandLandmarker.create_from_options(options)

    def landmarkers(self):
        """(mediapipe, THREADS landmarkers), or None when they can't be made."""
        models = []
        try:
            for _ in range(THREADS):
                mp, model = self.model()
                models.append(model)
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            logging.getLogger(__name__).warning("Hand landmarks unavailable, using wrists: %s", error)
            for model in models:
                model.close()
            return None
        return mp, models

    def detect(self, video, doc, tick):
        if (made := self.landmarkers()) is None:
            return None
        mp, models = made
        hits = {s: [None] * doc["frames"] for s in WRIST}
        free = SimpleQueue()  # a landmarker is not thread-safe: each frame borrows one
        for model in models:
            free.put(model)

        def look(frame, windows, joints):
            model = free.get()
            try:
                return self.frame(frame, windows, joints, mp, model)
            finally:
                free.put(model)

        def store(f, found):
            for side, xy in found.result().items():
                hits[side][f] = xy
        pool, waiting = ThreadPoolExecutor(THREADS), deque()
        try:
            for f, *job in self.jobs(video, doc, tick):
                waiting.append((f, pool.submit(look, *job)))
                if len(waiting) > 2 * THREADS:  # decoding is faster: never hold more than a few frames
                    store(*waiting.popleft())
            while waiting:
                store(*waiting.popleft())
        finally:
            pool.shutdown(cancel_futures=True)  # waits for the running ones: a landmarker closes only when idle
            for model in models:
                model.close()
        return hits

    @staticmethod
    def jobs(video, doc, tick):
        """(frame number, image, windows, joints) of each posed frame with a wrist to look at."""
        cap = cv2.VideoCapture(video)
        try:
            for f, raw in enumerate(doc["raw"]):
                if not cap.grab():
                    break
                tick(f + 1)
                if f % doc["params"]["stride"]:
                    continue
                joints = [p[:2] if p else None for p in raw]
                if windows := crops(joints, doc["width"], doc["height"]):
                    ok, frame = cap.retrieve()
                    if ok:
                        yield f, frame, windows, joints
        finally:
            cap.release()

    @staticmethod
    def frame(frame, windows, joints, mp, model):
        hands = []
        for x, y, size in windows:
            rgb = cv2.cvtColor(frame[y:y+size, x:x+size], cv2.COLOR_BGR2RGB)
            result = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            for landmarks in result.hand_landmarks:
                hands.append(np.array([[p.x, p.y] for p in landmarks]) * size + [x, y])
        return associate(hands, joints, frame.shape[1], frame.shape[0])


class CudaGripEstimator(GripEstimator):
    """The same two networks on CUDA, a batch of crops at a time (hand_net.py). MediaPipe when CUDA can't."""

    def nets(self):
        from ricardovsky.engines.pose.hand_net import HandNets

        return HandNets(weights(self.models))

    def detect(self, video, doc, tick):
        try:
            return self.batches(self.nets(), video, doc, tick)
        except (AssertionError, RuntimeError) as error:  # torch without CUDA, no card, or its memory is full
            logging.getLogger(__name__).warning("Hand landmarks on the CPU, CUDA failed: %s", error)
            return super().detect(video, doc, tick)

    def batches(self, nets, video, doc, tick):
        hits = {s: [None] * doc["frames"] for s in WRIST}

        def look(jobs):
            found = iter(nets([frame[y:y+size, x:x+size] for _, frame, windows, _ in jobs for x, y, size in windows]))
            for f, _, windows, joints in jobs:
                hands = [hand * size + [x, y] for x, y, size in windows for hand in next(found)]
                for side, xy in associate(hands, joints, doc["width"], doc["height"]).items():
                    hits[side][f] = xy
        with ThreadPoolExecutor(1) as pool:  # the next frames are decoded while the GPU works
            waiting = None
            for jobs in batched(self.jobs(video, doc, tick), 8):  # up to 16 crops, one batch
                if waiting:
                    waiting.result()
                waiting = pool.submit(look, jobs)
            if waiting:
                waiting.result()
        return hits


def grips(racket, hands):
    """Project observed knuckles onto the lower handle. Never move the physical butt."""
    if not racket or racket.get("tracked") or racket.get("inferred"):
        return {}
    tip, base, butt = racket["kp"][:3]
    butt = racket.get("handle_estimate", butt)
    if any(p is None or p[2] < .3 for p in (tip, base, butt)):
        return {}
    axis = np.subtract(tip[:2], butt[:2])
    length = np.linalg.norm(axis)
    if length < 10:
        return {}
    unit = axis / length
    end = min(.30 * length, .65 * (np.subtract(base[:2], butt[:2]) @ unit))
    result = {}
    for side, point in hands.items():
        if point is None:
            continue
        along = np.subtract(point, butt[:2]) @ unit
        projected = butt[:2] + unit * along
        if 0 <= along <= end and dist(point, projected) <= max(3, .09 * length):
            result[side] = projected.round(2).tolist()
    return result
