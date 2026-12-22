"""YOLO pose + BoT-SORT on every stride-th frame. The torch/ultralytics boundary: imported only when a run starts."""
from ricardovsky.engines.pose.base import PoseEstimator
from ricardovsky.registry import register


@register("pose.estimator", "yolo")
class YoloPoseEstimator(PoseEstimator):
    """Ultralytics YOLO pose (params.model) tracked by params.tracker."""

    def version(self):
        import ultralytics

        return ultralytics.__version__

    def detect(self, video, progress=None):
        """Independent frames. Indices are local to each frame, never track IDs."""
        from ultralytics import YOLO

        boxes, kp, count = {}, {}, 0
        for count, r in enumerate(YOLO(self.params.model).predict(video, stream=True, verbose=False), 1):
            if progress:
                progress(count)
            if not len(r.boxes):
                continue
            for i, (box, points) in enumerate(zip(r.boxes.xywh.tolist(), r.keypoints.data.cpu().numpy())):
                boxes.setdefault(i, {})[count - 1] = box
                kp[i, count - 1] = points
        return boxes, kp, count

    def track(self, video, progress=None, stride=1):
        from ultralytics import YOLO

        boxes, kp = {}, {}
        n = -1
        results = YOLO(self.params.model).track(video, stream=True, persist=True, tracker=self.params.tracker, verbose=False,
                                                vid_stride=stride)
        for n, r in enumerate(results):
            if progress:
                progress((n + 1) * stride)
            if r.boxes.id is None:
                continue
            for tid, box, k in zip(r.boxes.id.int().tolist(), r.boxes.xywh.tolist(), r.keypoints.data.cpu().numpy()):
                boxes.setdefault(tid, {})[n] = box
                kp[tid, n] = k
        return boxes, kp, n + 1
