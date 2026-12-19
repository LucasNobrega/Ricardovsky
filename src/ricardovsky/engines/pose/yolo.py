"""YOLO pose + BoT-SORT on every frame. The torch/ultralytics boundary: imported only when a run starts."""
from ricardovsky.engines.pose.base import PoseEstimator
from ricardovsky.registry import register


@register("pose.estimator", "yolo")
class YoloPoseEstimator(PoseEstimator):
    """Ultralytics YOLO pose (params.model) tracked by params.tracker."""

    def version(self):
        import ultralytics

        return ultralytics.__version__

    def track(self, video, progress=None):
        from ultralytics import YOLO

        boxes, kp = {}, {}
        n = -1
        results = YOLO(self.params.model).track(video, stream=True, persist=True, tracker=self.params.tracker, verbose=False)
        for n, r in enumerate(results):
            if progress:
                progress(n + 1)
            if r.boxes.id is None:
                continue
            for tid, box, k in zip(r.boxes.id.int().tolist(), r.boxes.xywh.tolist(), r.keypoints.data.cpu().numpy()):
                boxes.setdefault(tid, {})[n] = box
                kp[tid, n] = k
        return boxes, kp, n + 1
