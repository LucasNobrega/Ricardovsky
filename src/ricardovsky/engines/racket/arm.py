"""Offline planar arm model (#117). Source pixels, +y down, positive angles clockwise.

Input arrays contain coordinates only, NaN where unseen. Handedness selects the
COCO arm without reflecting the image. The wrist is the pivot. The butt of the
physical handle is a separate point that can protrude beyond it.
"""
from dataclasses import dataclass

import numpy as np

from ricardovsky.domain.motion import runs
from ricardovsky.engines.racket.track import ARM, HANDLE, TOP, rot, wrap


@dataclass(frozen=True)
class ArmState:
    """One row per sample. Links run from shoulder to elbow to wrist to racket tip."""

    shoulder: np.ndarray  # (n, 2)
    lengths: np.ndarray  # (n, 3) projected pixels
    angles: np.ndarray  # (n, 3) upper-arm heading, elbow turn, wrist-to-tip turn in radians
    shape: np.ndarray  # (n, 5, 2) racket points in the wrist-to-tip frame, in units of that length
    measured_butt: np.ndarray | None = None  # original pixels, independent of the fitted pose

    @classmethod
    def observe(cls, pose, racket, hand):
        """Encode (n, 17, 2) body and (n, 5, 2) physical racket observations."""
        pose, racket = np.asarray(pose, float), np.asarray(racket, float)
        if pose.shape != (len(pose), 17, 2) or racket.shape != (len(pose), 5, 2):
            raise ValueError("Expected one 17-joint pose and five racket points per sample, xy only")
        elbow, wrist = ARM[hand]
        arm = pose[:, [elbow - 2, elbow, wrist]]
        links = np.diff(np.concatenate((arm, racket[:, TOP:TOP + 1]), axis=1), axis=1)
        lengths = np.linalg.norm(links, axis=2)
        heading = np.arctan2(links[:, :, 1], links[:, :, 0])
        heading[lengths < 1] = np.nan  # a subpixel link gives no usable direction
        turns = np.column_stack((heading[:, 0], wrap(np.diff(heading, axis=1))))
        local = (racket - arm[:, 2:3]) @ rot(heading[:, 2])
        shape = local / np.maximum(lengths[:, 2, None, None], 1)
        return cls(arm[:, 0], lengths, turns, shape, racket[:, HANDLE].copy())

    def forward(self):
        """Project the current state to shoulder, elbow, wrist and five physical racket points."""
        heading = np.cumsum(self.angles, axis=1)
        unit = np.stack((np.cos(heading[:, :2]), np.sin(heading[:, :2])), axis=2)
        links = unit * self.lengths[:, :2, None]
        arm = np.cumsum(np.concatenate((self.shoulder[:, None], links), axis=1), axis=1)
        offsets = self.shape * self.lengths[:, 2, None, None]
        racket = arm[:, 2:3] + offsets @ rot(heading[:, 2]).transpose(0, 2, 1)
        return arm, racket


def angular_motion(angles, seconds, cuts=()):
    """Unwrapped radians, rad/s and rad/s² at sample times in video seconds.

    Cuts index the first sample of each new shot or player. Different joints
    can disappear independently. Never differentiate across a missing angle.
    """
    angles, seconds = np.asarray(angles, float), np.asarray(seconds, float)
    if angles.ndim != 2 or seconds.shape != (len(angles),):
        raise ValueError("Expected a timestamp for every row of joint angles")
    if not np.isfinite(seconds).all() or (np.diff(seconds) <= 0).any():
        raise ValueError("Sample times must be finite and strictly increasing")
    cuts = tuple(cuts)
    result = np.full((3, *angles.shape), np.nan)
    for j, values in enumerate(angles.T):
        for a, b in runs(np.isfinite(values)):
            result[:, a:b, j] = differentiate(values[a:b], seconds[a:b], a, cuts)
    return tuple(result)


def differentiate(values, times, start, cuts):
    out = np.full((3, len(values)), np.nan)
    boundaries = sorted({c - start for c in cuts if start < c < start + len(values)})
    for a, b in zip([0, *boundaries], [*boundaries, len(values)]):
        theta = out[0, a:b] = np.unwrap(values[a:b])
        if b - a >= 2:
            speed = out[1, a:b] = np.gradient(theta, times[a:b], edge_order=min(2, b - a - 1))
        if b - a >= 3:
            out[2, a:b] = np.gradient(speed, times[a:b], edge_order=2)
    return out
