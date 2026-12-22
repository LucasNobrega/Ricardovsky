"""The frames a detector skips (TLD-0040): with one frame measured in k, each skipped one is a point on the straight line
between the measurements just before and after it. Nothing is filled when either is missing, across a cut, or when the
two are too far apart to be the same thing. numpy only."""
import warnings

import numpy as np


def stride(fps, max_fps):
    """k: one frame in k is measured, so about max_fps a second; 1 below 1.5 x max_fps, and when max_fps is 0."""
    return max(1, round(fps / max_fps)) if max_fps else 1


def between(a, k, cuts=(), same=None):
    """a: (frames, ...) floats, NaN where unseen, measured at frames 0, k, 2k... Returns a copy, the frames between two
    measurements filled. cuts: frames where a new shot starts. same(before, after) -> (n,) bool: they may be joined."""
    out = np.array(a, float)
    left = np.arange(0, len(out) - k, k)
    if k < 2 or not len(left):
        return out
    before, after = out[left], out[left + k]
    ok = np.ones(len(left), bool) if same is None else np.asarray(same(before, after), bool)
    for c in cuts:
        ok &= ~((left < c) & (c <= left + k))
    for j in range(1, k):
        out[left[ok] + j] = before[ok] + (after[ok] - before[ok]) * j / k
    return out


def same_person(before, after):
    """(n, 17, 2) joints: the body moved less than half its own size (a sprint is an eighth of it in 1/30 s)."""
    with warnings.catch_warnings():  # nobody in a frame: all NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        size = np.nanmax(np.nan_to_num(np.nanmax(before, 1) - np.nanmin(before, 1)), axis=1)
        moved = np.nan_to_num(np.nanmedian(np.linalg.norm(after - before, axis=2), axis=1), nan=np.inf)
    return moved < size / 2


def same_racket(before, after):
    """(n, points, 2), top and handle first and third: the handle moved less than a racket's length."""
    length = np.maximum(*(np.linalg.norm(r[:, 0] - r[:, 2], axis=1) for r in (before, after)))
    return np.linalg.norm(after[:, 2] - before[:, 2], axis=1) < length
