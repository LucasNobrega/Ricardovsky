"""Racket (TLD-0011): YOLO26-pose fine-tuned on RacketVision's tennis rackets (train_racket.py) finds every racket's
box and 5 keypoints per frame; the near player's is the one whose handle is nearest their racket-hand wrist.
ultralytics, numpy."""
import numpy as np

HANDLE = 2  # keypoint order: top, bottom, handle, left, right (train_racket.KEYPOINTS)
WRISTS = {"left": [(7, 9)], "right": [(8, 10)], None: [(7, 9), (8, 10)]}  # (elbow, wrist) in the pose file's order


def detect(video, weights, imgsz=960, conf=0.25, progress=None, total=None):
    """Per decoded frame, every racket: [[(box [cx, cy, w, h], kp [[x, y, conf] x 5]), ...], ...] in source pixels."""
    from ultralytics import YOLO
    out = []
    for r in YOLO(str(weights)).predict(str(video), stream=True, imgsz=imgsz, conf=conf, verbose=False):
        if len(r.boxes):
            boxes = r.boxes.xywh.cpu().numpy().round(1)
            kps = np.concatenate([r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()[..., None]], -1)
            out.append([(b.tolist(), k.round(2).tolist()) for b, k in zip(boxes, kps)])
        else:
            out.append([])
        if progress and total:
            progress(min(len(out) / total, 0.99))
    return out


def near(rackets, joints, hand=None, reach=1.0):
    """The near player's racket in one frame: the one whose handle is nearest the racket-hand wrist (either wrist
    when the hand is unknown), within reach forearms (elbow to wrist); None when no racket is that close."""
    if not rackets or not joints:
        return None
    best, best_d = None, np.inf
    for elbow, wrist in WRISTS[hand]:
        e, w = joints[elbow], joints[wrist]
        if not e or not w:
            continue
        forearm = np.hypot(w[0] - e[0], w[1] - e[1])
        for box, kp in rackets:
            d = np.hypot(kp[HANDLE][0] - w[0], kp[HANDLE][1] - w[1])
            if d <= reach * forearm and d < best_d:
                best, best_d = (box, kp), d
    return best
