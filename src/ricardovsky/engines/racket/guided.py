"""Near-player racket inference in source-pixel crops. One model instance per video."""
from dataclasses import dataclass

import numpy as np

from ricardovsky.engines.racket.yolo import (
    WRISTS,
    WristSelector,
    YoloRacketDetector,
    YoloRacketParams,
)
from ricardovsky.registry import register


@dataclass(frozen=True)
class GuidedParams(YoloRacketParams):
    radius: float = 3.5  # forearms around each usable wrist
    min_imgsz: int = 384
    retry: bool = True

    def __post_init__(self):
        if not 0 < self.radius < np.inf or not 0 < self.min_imgsz <= self.imgsz:
            raise ValueError("guided racket needs positive radius and 0 < min_imgsz <= imgsz")


def region(joints, hand, width, height, params):
    """Bound the reach of either possible racket arm. Torso scale protects foreshortened arms."""
    if not joints:
        return None
    spans = [np.linalg.norm(np.subtract(joints[a], joints[b])) for a, b in ((5, 11), (6, 12))
             if joints[a] and joints[b]]
    arms = [(joints[w], np.linalg.norm(np.subtract(joints[w], joints[e]))) for e, w in WRISTS[hand]
            if joints[e] and joints[w]]
    if not arms:
        return None
    scale = max(max(length for _, length in arms), .55 * max(spans, default=0))
    wrists = np.array([w for w, _ in arms])
    if scale < 4 or not np.isfinite(scale) or not np.isfinite(wrists).all():
        return None
    margin = params.radius * scale
    x, y = np.maximum(0, np.floor(wrists.min(0) - margin)).astype(int)
    right, bottom = np.minimum([width, height], np.ceil(wrists.max(0) + margin)).astype(int)
    side = max(right - x, bottom - y)
    if right <= x or bottom <= y or side >= .9 * max(width, height):
        return None
    # Small players need magnification. Limit unnecessary upscaling on already detailed crops.
    size = int(np.clip(32 * np.ceil(1.5 * side / 32), params.min_imgsz, params.imgsz))
    return x, y, right, bottom, size


def translated(detections, x, y):
    """Ultralytics already undoes its letterbox. Translate centers and all five joints."""
    return [([float(cx + x), float(cy + y), w, h],
             [[float(u + x), float(v + y), conf] for u, v, conf in kp])
            for (cx, cy, w, h), kp in detections]


@register("racket.detector", "guided")
class GuidedRacketDetector(YoloRacketDetector):
    Params = GuidedParams

    def frame(self, predict, image, joints, hand, selector):
        crop = region(joints, hand, image.shape[1], image.shape[0], self.params)
        if crop:
            x, y, right, bottom, size = crop
            found = translated(predict(image[y:bottom, x:right], size), x, y)
            if not self.params.retry or selector.near(found, joints, hand) is not None:
                return found
        return predict(image, self.params.imgsz)

    def detect(self, video, weights, progress=None, total=None, *, pose=None, hand=None, selector=None,
               stride=1):
        import cv2
        from ultralytics import YOLO

        model = YOLO(str(weights))

        def predict(image, size):
            result, = model.predict(image, imgsz=size, conf=self.params.conf, verbose=False)
            return self.rackets(result)

        cap = cv2.VideoCapture(str(video))
        out = []
        selector = selector or WristSelector()
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot read {video}")
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                if len(out) % stride:
                    out.append([])
                    continue
                joints = pose[len(out)] if pose is not None and len(out) < len(pose) else None
                out.append(self.frame(predict, image, joints, hand, selector))
                if progress and total:
                    progress(min(len(out) / total, .99))
        finally:
            cap.release()
        return out
