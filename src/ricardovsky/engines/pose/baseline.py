"""Frame-local pose strategies. Manual selections still need identities across frames."""
import numpy as np

from ricardovsky.engines.between import between, same_person
from ricardovsky.engines.pose.base import PlayerStitcher, Smoother
from ricardovsky.engines.pose.pipeline import PosePipeline
from ricardovsky.engines.pose.yolo import YoloPoseEstimator
from ricardovsky.registry import register


@register("pose.estimator", "yolo_frame")
class FrameEstimator(YoloPoseEstimator):
    """YOLO predictions indexed within each frame. Indices are not persistent IDs."""

    def track(self, video, progress=None, stride=1):
        from ultralytics import YOLO

        boxes, kp, count = {}, {}, 0
        results = YOLO(self.params.model).predict(video, stream=True, verbose=False, vid_stride=stride,
                                                  batch=4)  # the same output as one at a time, faster; 8 gains no more
        for count, r in enumerate(results, 1):
            if progress:
                progress(count * stride)
            if not len(r.boxes):
                continue
            for i, (box, points) in enumerate(zip(r.boxes.xywh.tolist(), r.keypoints.data.cpu().numpy())):
                boxes.setdefault(i, {})[count - 1] = box
                kp[i, count - 1] = points
        return boxes, kp, count


@register("pose.stitcher", "frame")
class FrameSelection(PlayerStitcher):
    """Largest box in the current frame on the requested half."""

    def stitch(self, boxes, fps, ground=None, half="near", picks=()):
        rows = [(f, i, box) for i, track in boxes.items() for f, box in track.items()]
        far = np.zeros(len(rows), dtype=bool)
        if ground and rows:
            far = ground([f for f, _, _ in rows], [(x, y + h/2) for _, _, (x, y, _, h) in rows])[:, 1] > 0
        chosen, areas = {}, {}
        for (f, i, (_, _, w, h)), other in zip(rows, far):
            if other == (half == "far") and w*h > areas.get(f, 0):
                chosen[f], areas[f] = i, w*h
        return chosen, []


@register("pose.smoother", "measured")
class MeasuredJoints(Smoother):
    def smooth(self, kps, fps, cuts=()):
        return np.where(kps[..., 2:] >= self.params.conf, kps[..., :2], np.nan)


class MeasuredPosePipeline(PosePipeline):
    """Preserve all detector candidates alongside the selected players. A fast video is measured on one frame in k and
    the frames between are joined by straight lines (TLD-0040): raw holds the measurements only."""

    def __init__(self, estimator, stitcher, smoother, picked=None):
        super().__init__(estimator, stitcher, smoother)
        self.picked = picked

    def smooth(self, raw, fps, cuts):
        return between(super().smooth(raw, fps, cuts), self.k, cuts, same_person)

    def player(self, boxes, kp, frames, fps, ground=None, half="near", picks=()):
        if half == "near":
            self.detections = [[] for _ in range(frames)]
            for (tid, f), joints in kp.items():
                pts = [[round(float(v), 2) for v in p] if np.isfinite(p).all() else None for p in joints]
                self.detections[f].append({"box": boxes[tid][f], "kp": pts})
        return super().player(boxes, kp, frames, fps, ground, half, picks)

    def run(self, video, progress=None, ground=None, picks=None):
        if self.picked and any((picks or {}).values()):
            return self.picked.run(video, progress, ground, picks)
        doc, raw, sm, count = super().run(video, progress, ground, picks)
        doc["detections"] = [[] for _ in range(doc["frames"])]
        doc["detections"][::self.k] = self.detections[:len(doc["detections"][::self.k])]
        for side, points in (doc.get("hands") or {}).items():
            xy = between([p or (np.nan, np.nan) for p in points], self.k)
            doc["hands"][side] = [None if np.isnan(p).any() else p.round(2).tolist() for p in xy]
        del self.detections
        doc["params"].update(pipeline="baseline", estimator=self.estimator.name)
        if isinstance(self.estimator, FrameEstimator):
            doc["params"]["tracker"] = None
        return doc, raw, sm, count
