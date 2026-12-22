"""YOLO pose + BoT-SORT on every stride-th frame. The torch/ultralytics boundary: imported only when a run starts."""
import os
from concurrent.futures import ThreadPoolExecutor

from ricardovsky.engines.pose.base import PoseEstimator
from ricardovsky.registry import register


class CameraAhead:
    """BoT-SORT's camera motion (its gmc), started for a whole batch while the GPU still works on it. On one core it took
    longer than the pose net. The motion between two frames needs only those two, so each pair is a job of its own, run
    by the same ultralytics code: the same numbers."""

    def __init__(self, gmc, pool):
        self.make, self.method, self.pool = (lambda: type(gmc)(gmc.method, gmc.downscale)), gmc.method, pool
        self.before, self.jobs = None, {}

    def start(self, images):
        for image in images:
            self.jobs[id(image)] = self.pool.submit(self.motion, self.before, image)
            self.before = image

    def motion(self, before, image):
        gmc = self.make()
        if before is not None:
            gmc.apply(before)
        return gmc.apply(image)

    def apply(self, image, detections=None):
        return self.jobs.pop(id(image)).result()

    def reset_params(self):
        """One video, one run: nothing to reset."""


@register("pose.estimator", "yolo")
class YoloPoseEstimator(PoseEstimator):
    """Ultralytics YOLO pose (params.model) tracked by params.tracker."""

    def version(self):
        import ultralytics

        return ultralytics.__version__

    def track(self, video, progress=None, stride=1):
        from ultralytics import YOLO

        boxes, kp = {}, {}
        n = -1
        model = YOLO(self.params.model)
        with ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2))) as pool:
            def ahead(predictor):
                tracker = predictor.trackers[0]
                if getattr(getattr(tracker, "gmc", None), "method", None) == "sparseOptFlow":
                    tracker.gmc = tracker.gmc if isinstance(tracker.gmc, CameraAhead) else CameraAhead(tracker.gmc, pool)
                    tracker.gmc.start(predictor.batch[1])
            model.add_callback("on_predict_batch_start", ahead)
            results = model.track(video, stream=True, persist=True, tracker=self.params.tracker, verbose=False,
                                  vid_stride=stride, batch=4)  # the same output as one at a time, faster
            for n, r in enumerate(results):
                if progress:
                    progress((n + 1) * stride)
                if r.boxes.id is None:
                    continue
                for tid, box, k in zip(r.boxes.id.int().tolist(), r.boxes.xywh.tolist(), r.keypoints.data.cpu().numpy()):
                    boxes.setdefault(tid, {})[n] = box
                    kp[tid, n] = k
        return boxes, kp, n + 1
