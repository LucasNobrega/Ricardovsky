"""Training data (TLD-0026): the labelling tasks, what a frame's label must be, and which frame to label next.
A task declares its objects: a box and N named points each. The page draws whatever the task declares, so a new task
(the ball, the court's keypoints) is a new entry here, not a new page. numpy only."""
from dataclasses import dataclass

import numpy as np

from ricardovsky.domain.errors import Invalid

MIN_GAP_S = 1.0  # a frame to label is at least this far from a labelled one of the same video: no near-copies
AROUND_S = 0.5  # mode "strokes": frames this close to a stroke's contact (its middle without one)
GUESS_CONF = 0.3  # a guessed point below this confidence starts unplaced


@dataclass(frozen=True)
class Task:
    label: str
    points: tuple  # the names, in the model's order
    point_labels: tuple  # as the page shows them


TASKS = {  # the racket's points in RacketVision's order, which the racket model (engines/racket/train.py) reads
    "racket": Task("Racket", ("top", "bottom", "handle", "left", "right"),
                   ("head tip", "head base", "handle", "head left", "head right")),
}


def task(name):
    if name not in TASKS:
        raise Invalid(f"unknown task {name!r}: one of {', '.join(TASKS)}")
    return TASKS[name]


def check(name, objects, width, height):
    """A frame's objects: each box inside the picture with x0 < x1, y0 < y1; exactly the task's points, each null or
    [x, y, v]: v 2 (seen) or 1 (hidden but placed) inside the picture, 0 (the edge cuts it off, so estimated) outside, at
    most one picture away. Invalid otherwise."""
    n = len(task(name).points)
    for i, o in enumerate(objects):
        x0, y0, x1, y1 = o["box"]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise Invalid(f"object {i}: the box must be inside the {width}x{height} picture, x0 < x1 and y0 < y1")
        if len(o["points"]) != n:
            raise Invalid(f"object {i}: {len(o['points'])} points, the task has {n}")
        for p in o["points"]:
            if p is None:
                continue
            x, y, v = p
            inside = 0 <= x <= width and 0 <= y <= height
            if v not in ((1, 2) if inside else (0,)) or not (-width <= x <= 2 * width and -height <= y <= 2 * height):
                raise Invalid(f"object {i}: a point needs v 1 or 2 inside the picture, 0 outside it: {p}")


def candidates(n, fps, taken, windows=None, min_gap_s=MIN_GAP_S):
    """The frames of a video still to label: not labelled or skipped, and not closer than min_gap_s to a labelled one.
    taken: {frame: status}; windows: [(first, end)] frames to draw from (mode strokes), None: the whole video."""
    ok = np.ones(n, bool) if windows is None else np.zeros(n, bool)
    for a, b in windows or ():
        ok[max(a, 0):max(min(b, n), 0)] = True
    g = max(round(min_gap_s * fps), 1)
    for f, status in taken.items():
        if status == "done":
            ok[max(f - g + 1, 0):max(f + g, 0)] = False
        elif 0 <= f < n:
            ok[f] = False
    return np.flatnonzero(ok)


def windows(strokes, fps, around_s=AROUND_S):
    """[(first, end)] frames within around_s of each stroke's contact, or its middle when it has none (live strokes)."""
    out = []
    for s in strokes:
        t = s["contact_s"] if s["contact_s"] is not None else (s["start_s"] + s["end_s"]) / 2
        out.append((round((t - around_s) * fps), round((t + around_s) * fps) + 1))
    return out


def guess(racket, width, height):
    """The objects file's racket at a frame ({box [cx, cy, w, h], kp [[x, y, conf] x 5]} or None) as the racket task's
    objects: the box clipped to the picture, a point unplaced below GUESS_CONF or outside it."""
    if not racket or racket.get("inferred"):
        return []
    # Keep the physical handle target independent of the wrist used to draw the grip.
    cx, cy, w, h = racket.get("box_estimate", racket["box"])
    points = list(racket["kp"])
    if "handle_estimate" in racket:
        points[2] = racket["handle_estimate"]
    x0, y0, x1, y1 = max(cx - w / 2, 0), max(cy - h / 2, 0), min(cx + w / 2, width), min(cy + h / 2, height)
    if not (x0 < x1 and y0 < y1):
        return []
    pts = [[round(x, 1), round(y, 1), 2] if c >= GUESS_CONF and 0 <= x <= width and 0 <= y <= height else None
           for x, y, c in points]
    return [{"box": [round(v, 1) for v in (x0, y0, x1, y1)], "points": pts}]


def priority(track, eligible):
    """Rank eligible frames within one training recording using saved near-player keypoints only."""
    def score(n):
        r = track[n]
        if not r:
            if 0 < n < len(track) - 1 and track[n - 1] and track[n + 1]:
                return 1.2, "One-frame gap in the racket track"
            return None
        if r.get("tracked"):
            return 1.1, "Estimated by tracking between detections"
        # Scores near 0.5 give the largest binary uncertainty. A single doubtful point matters.
        uncertainty = max(1 - abs(2 * c - 1) for _, _, c in r["kp"])
        return uncertainty, f"Keypoint uncertainty {uncertainty:.0%}"

    ranked = ((value[0], -int(n), value[1]) for n in eligible if n < len(track) and (value := score(n)))
    best = max(ranked, default=None)
    return (-best[1], best[2]) if best else None
