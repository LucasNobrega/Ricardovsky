"""Hidden joints: does the full-body fit recover them better than a straight line in time? The reference is the pose
model's own hidden detection, so this measures agreement with the detector, not anatomical accuracy."""
import math
from itertools import pairwise
from statistics import median

import numpy as np

from ricardovsky.engines.racket.benchmark import GAPS, boundaries
from ricardovsky.engines.racket.body import FIRST, HIPS, SHOULDERS, fit
from ricardovsky.engines.racket.joint import interpolate

PARTS = {"arms": (7, 8, 9, 10), "legs": (13, 14, 15, 16), "trunk": (*SHOULDERS, *HIPS)}
EDGE = 5  # frames needed on each side. The smoother mixes neighbours, so there its points have seen inside the gap.
PIECE = 300  # the longest stretch of a shot fitted at once, frames


def array(rows, width):
    return np.array([[p or [np.nan] * width for p in (row or [None] * 17)] for row in rows], float)


def rows(points):
    return [[p.tolist() if np.isfinite(p).all() else None for p in frame] for frame in points]


def windows(raw, size):
    """[(joint, start)] of gaps with the joint detected inside and beside them. A joint's gaps lie a second apart and
    the joints take turns, so few are hidden at the same time."""
    step = size + 25
    order = [j for turn in zip(*PARTS.values()) for j in turn]  # parts alternate: never the whole trunk at once
    return [(j, a) for k, j in enumerate(order) for a in range(EDGE + k * step // len(order), len(raw) - size - EDGE + 1, step)
            if np.isfinite(raw[a - EDGE:a + size + EDGE, j]).all()]


def errors(raw, smooth, seconds, hand, size):
    """(joint, line error, fit error) in pixels per hidden frame that both can fill."""
    raw_seen, start = raw.copy(), smooth.copy()
    gaps = windows(raw, size)
    if not gaps:
        return
    for j, a in gaps:
        start[a - EDGE:a + size + EDGE, j] = raw[a - EDGE:a + size + EDGE, j, :2]
        raw_seen[a:a + size, j] = start[a:a + size, j] = np.nan
    n = len(raw)
    fitted, _ = fit({"raw": rows(raw_seen), "smooth": rows(start), "seconds": seconds, "hand": hand}, [None] * n, [None] * n, [0, n])
    line = interpolate(start, seconds)
    for j, a in gaps:
        for f in range(a, a + size):
            p = fitted[f] and fitted[f]["kp"][j - FIRST]
            if p:
                yield j, math.dist(line[f, j], raw[f, j, :2]), math.dist(p[:2], raw[f, j, :2])


def body_gaps(clip, lengths=GAPS):
    """{part: {gap: {"line" or "body": [errors in torso lengths]}}}."""
    seconds = np.asarray(clip["seconds"], float)
    part = {j: name for name, joints in PARTS.items() for j in joints}
    out = {name: {str(size): {"line": [], "body": []} for size in lengths} for name in PARTS}
    for start, stop in pairwise(boundaries(clip)):
        for a in range(start, stop, PIECE):
            raw, smooth = (array(clip[key][a:min(a + PIECE, stop)], w) for key, w in (("raw", 3), ("smooth", 2)))
            torso = np.linalg.norm(smooth[:, SHOULDERS].mean(1) - smooth[:, HIPS].mean(1), axis=1)
            if not (torso > 1).any():
                continue
            scale = np.median(torso[torso > 1])
            for size in lengths:
                for j, line, body in errors(raw, smooth, seconds[a:a + len(raw)], clip["hand"], size):
                    out[part[j]][str(size)]["line"].append(line / scale)
                    out[part[j]][str(size)]["body"].append(body / scale)
    return out


def table(report):
    lines = ["| Hidden | Frames | Joints | Line median | Body median | Line p90 | Body p90 |", "|---|---|---|---|---|---|---|"]
    for name, sizes in report.items():
        for size, r in sizes.items():
            if r["line"]:
                values = [median(r["line"]), median(r["body"]), np.percentile(r["line"], 90), np.percentile(r["body"], 90)]
                lines.append(f"| {name} | {size} | {len(r['line'])} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    return "\n".join(lines) + "\n"
