"""Racket (TLD-0011): YOLO26-pose fine-tuned on RacketVision's tennis rackets (train.py) finds every racket's box and
5 keypoints per frame; the near player's is the one whose handle is nearest their racket-hand wrist.
ultralytics, numpy."""
from dataclasses import dataclass

import numpy as np

from ricardovsky.engines.racket.base import NearRacketSelector, RacketDetector
from ricardovsky.registry import register

HANDLE = 2  # keypoint order: top, bottom, handle, left, right (train.KEYPOINTS)
WRISTS = {"left": [(7, 9)], "right": [(8, 10)], None: [(7, 9), (8, 10)]}  # (elbow, wrist) in the pose file's order


@dataclass(frozen=True)
class YoloRacketParams:
    imgsz: int = 960  # the size it was trained at
    conf: float = 0.25  # the lowest box confidence kept


@dataclass(frozen=True)
class WristParams:
    reach: float = 1.0  # forearms (elbow to wrist) from the wrist to the handle, at most


@register("racket.detector", "yolo")
class YoloRacketDetector(RacketDetector):
    Params = YoloRacketParams
    FILE = "racket-yolo26s-pose.pt"  # make train-racket writes it to data/models/

    def weights(self, models):
        return models / self.FILE

    def detect(self, video, weights, progress=None, total=None, *, pose=None, hand=None, selector=None,
               stride=1):
        from ultralytics import YOLO

        out = []
        for r in YOLO(str(weights)).predict(str(video), stream=True, imgsz=self.params.imgsz, conf=self.params.conf,
                                            batch=4, vid_stride=stride, verbose=False):  # the same output as one at a time, faster
            out += [self.rackets(r), *([] for _ in range(stride - 1))]
            if progress and total:
                progress(min(len(out) / total, 0.99))
        return out

    @staticmethod
    def rackets(r):
        if not len(r.boxes):
            return []
        boxes = r.boxes.xywh.cpu().numpy().round(1)
        kps = np.concatenate([r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()[..., None]], -1)
        return [(b.tolist(), k.round(2).tolist()) for b, k in zip(boxes, kps)]


@register("racket.selector", "wrist")
class WristSelector(NearRacketSelector):
    """The racket whose handle is nearest the racket-hand wrist (either wrist when the hand is unknown), within reach
    forearms (elbow to wrist); None when no racket is that close."""

    Params = WristParams

    def near(self, rackets, joints, hand=None):
        if not rackets or not joints:
            return None
        best, best_d = None, np.inf
        for elbow, wrist in WRISTS[hand]:
            e, w = joints[elbow], joints[wrist]
            if not e or not w:
                continue
            forearm = np.hypot(w[0] - e[0], w[1] - e[1])
            # A forearm pointing at the camera can project to just a few pixels.
            # Use the shoulder-to-hip distance on the same side as a scale floor.
            shoulder, hip = elbow - 2, elbow + 4
            if hip < len(joints) and joints[shoulder] and joints[hip]:
                torso = np.linalg.norm(np.subtract(joints[shoulder], joints[hip]))
                forearm = max(forearm, 0.35 * torso)
            for box, kp in rackets:
                d = np.hypot(kp[HANDLE][0] - w[0], kp[HANDLE][1] - w[1])
                if d <= self.params.reach * forearm and d < best_d:
                    best, best_d = (box, kp), d
        return best
