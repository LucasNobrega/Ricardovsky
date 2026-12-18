"""YOLO pose + BoT-SORT on every frame. The torch/ultralytics boundary: the only engine module importing them."""
import ultralytics
from ultralytics import YOLO

TRACKER = "botsort.yaml"
VERSION = ultralytics.__version__


def detect(video, model_path, progress=None):
    """Pose + tracking on every frame. Returns (boxes, keypoints, frames decoded):
    boxes {track id: {frame: (cx, cy, w, h)}} in source pixels, keypoints {(track id, frame): (17, 3) x, y, conf}.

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
    return boxes, kp, n + 1
