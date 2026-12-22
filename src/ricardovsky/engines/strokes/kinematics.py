"""Optional 2D features. All coordinates are in the mirrored racket-hand convention."""
from itertools import pairwise

import numpy as np

from ricardovsky.engines.strokes.decoding import segments

WIDTHS = {"robust": 2, "view": 7, "racket": 5, "cues": 3, "bio": 14}


def channels(options):
    return 85 + sum(width for key, width in WIDTHS.items() if options.get(key))


def fill(points):
    """Interpolate at most three missing ticks at 25 Hz, bounded on both sides."""
    for joint in points.transpose(1, 0, 2):
        seen = np.flatnonzero(np.isfinite(joint).all(1))
        for a, b in pairwise(seen):
            if 1 < b - a <= 4:
                joint[a:b + 1] = np.linspace(joint[a], joint[b], b - a + 1)


def anchors(points):
    from scipy.ndimage import median_filter

    fill(points)
    hips = points[:, [11, 12]].mean(1)
    shoulders = points[:, [5, 6]].mean(1)
    delta = hips - shoulders
    good = np.linalg.norm(delta, axis=1) > 1
    if good.any():
        offset = np.median(delta[good], axis=0)
        hips = np.where(np.isfinite(hips), hips, shoulders + offset)
        size = np.linalg.norm(delta, axis=1)
        scale = median_filter(np.where(good, size, np.median(size[good])), 5, mode="nearest")
    else:
        # Single visible side, or shoulder span as a last-resort scale.
        side = points[:, [11, 12]] - points[:, [5, 6]]
        valid = np.linalg.norm(side, axis=2) > 1
        span = np.linalg.norm(points[:, 6] - points[:, 5], axis=1)
        offset = np.median(side[valid], axis=0) if valid.any() else [0, np.median(span[span > 1]) if (span > 1).any() else 1.]
        scale = np.full(len(points), np.linalg.norm(offset))
        hips = np.where(np.isfinite(hips), hips, shoulders + offset)
    return hips, np.maximum(scale, 1.), good


def normalize(points, cuts):
    quality = np.isfinite(points[..., 0]).mean(1)
    anchor = np.zeros(len(points))
    x = np.zeros_like(points)
    for a, b in segments(len(points), cuts):
        center, size, anchor[a:b] = anchors(points[a:b])
        x[a:b] = (points[a:b] - center[:, None]) / size[:, None, None]
    return x, np.column_stack([quality, anchor])


def diff(x):
    return np.diff(x, axis=0, prepend=x[:1])


def norm(x):
    return np.linalg.norm(x, axis=-1)


def angle(x, y):
    return np.arctan2(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0], (x * y).sum(1)) / np.pi


def biomechanics(x):
    """Projected segment directions, joint flexion, reach and motion. Missing operands propagate."""
    f = x[:, :85].reshape(-1, 17, 5)
    p = np.where(f[:, :, 2:3] > 0, f[:, :, :2], np.nan).transpose(1, 0, 2)
    shoulder, hip = p[6] - p[5], p[12] - p[11]
    axis = np.tile([1., 0.], (len(x), 1))
    relative = p[10] - (p[5] + p[6]) / 2
    columns = [angle(axis, shoulder), angle(axis, hip), angle(hip, shoulder),
               abs(angle(p[6] - p[8], p[10] - p[8])), norm(p[10]), *relative.T, norm(p[10] - p[9]),
               abs(angle(p[11] - p[13], p[15] - p[13])), abs(angle(p[12] - p[14], p[16] - p[14])),
               norm(diff(diff(p[10]))), angle(np.roll(shoulder, 1, axis=0), shoulder),
               angle(np.roll(hip, 1, axis=0), hip), norm(diff(p[10]))]
    out = np.nan_to_num(np.column_stack(columns))
    out[0, -4:] = 0
    return out


def facing(x, window=200, clear=.3):
    """(frames,) bool: the player mostly faces the camera over 8 s, their right shoulder and hip on the picture's left.
    A body turns with each stroke, so one frame says little; an unclear stretch (a side view) stays as filmed."""
    f = x[:, :85].reshape(-1, 17, 5)
    side = np.sign(sum((f[:, right, 0] - f[:, left, 0]) * f[:, right, 2] * f[:, left, 2] for left, right in ((5, 6), (11, 12))))
    near = np.ones(min(window, len(x)))  # a longer window than the video would change the length
    return np.convolve(side, near, "same") < -clear * np.maximum(np.convolve(side != 0, near, "same"), 1)


def turn(x, where):
    """x, groups of (x, y, seen, dx, dy), as filmed from the opposite side on the frames where: the same body and racket
    hand with left and right of the picture swapped. Columns after the last whole group (robust's quality) stay."""
    out, n = x.copy(), x.shape[1] // 5 * 5
    out[np.ix_(where, range(0, n, 5))] *= -1
    out[np.ix_(where, range(3, n, 5))] *= -1
    return out


def view(x, camera):
    """Shoulder-axis projection plus optional recording metadata."""
    f = x[:, :85].reshape(-1, 17, 5)
    axis = f[:, 6, :2] - f[:, 5, :2]
    axis *= (f[:, 5, 2] * f[:, 6, 2])[:, None]
    relative = f[:, 10, :2] - f[:, 5:7, :2].mean(1)
    local = np.column_stack([(relative * axis).sum(1), relative[:, 0]*axis[:, 1] - relative[:, 1]*axis[:, 0]])
    local *= f[:, 10, 2:3] / np.maximum(.15, norm(axis)[:, None])
    camera = "rear" if camera == "behind" else camera
    return np.column_stack([local, norm(axis), *[np.full(len(x), camera == c) for c in ("front", "rear", "side", "court")]])


def trajectory(body, ticks):
    offset = (body.head[ticks] - body.racket[ticks]) / body.torso[ticks, None]
    return np.column_stack([np.nan_to_num(offset), np.isfinite(offset[:, 0]), np.nan_to_num(diff(offset))])


def augment(x, rng, options):
    """Drop one joint and perturb the camera roll. Recompute dependent channels."""
    x = x.copy()
    theta = rng.uniform(-.12, .12)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    f = x[:, :85].reshape(-1, 17, 5)
    f[:, :, :2] = f[:, :, :2] @ rot
    f[:, :, 3:] = f[:, :, 3:] @ rot
    f[:, rng.randrange(17)] = 0
    start = 85 + 2 * bool(options.get("robust"))
    if options.get("view"):
        x[:, start:start+3] = view(x, None)[:, :3]
        start += WIDTHS["view"]
    if options.get("racket"):
        x[:, start:start+2] = x[:, start:start+2] @ rot
        x[:, start+3:start+5] = x[:, start+3:start+5] @ rot
    if options.get("bio"):
        x[:, -WIDTHS["bio"]:] = biomechanics(x)
    return x
