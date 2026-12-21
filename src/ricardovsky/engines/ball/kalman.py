"""Ball association in normalized image coordinates. Predict across short gaps, emit measurements only."""
from bisect import bisect_right
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from ricardovsky.engines.ball.track import NearestPicker, TrackParams
from ricardovsky.registry import register


@dataclass(frozen=True)
class KalmanParams(TrackParams):
    measurement_noise: float = .003  # frame widths at confidence 1
    acceleration_noise: float = 3.0  # frame widths/s²
    gate: float = 4.0  # innovation in standard deviations

    def __post_init__(self):
        if not all(0 < v < np.inf for v in (self.measurement_noise, self.acceleration_noise, self.gate)):
            raise ValueError("Kalman noise and gate must be positive and finite")


class Motion:
    """Two independent constant-acceleration filters sharing a 3x3 covariance."""
    def __init__(self, f, candidate, width, params):
        self.params, self.width, self.frame = params, width, f
        self.state = np.zeros((3, 2))
        self.state[0] = np.array(candidate[:2]) / width
        self.last = self.state[0].copy()
        self.cov = np.diag([self.variance(candidate), params.max_speed**2, params.acceleration_noise**2])

    def variance(self, candidate):
        return (self.params.measurement_noise / max(.1, candidate[2]))**2

    def update(self, f, candidates, fps):
        """A miss leaves the last posterior untouched. Re-predict from there on the next observation."""
        dt = (f - self.frame) / fps
        transition = np.array([[1, dt, .5*dt*dt], [0, 1, dt], [0, 0, 1]])
        impulse = transition[:, 2] * self.params.acceleration_noise
        cov = transition @ self.cov @ transition.T + np.outer(impulse, impulse)
        predicted = transition @ self.state
        best = None
        for candidate in candidates:
            z = np.array(candidate[:2]) / self.width
            if np.linalg.norm(z - self.last) > self.params.max_speed * dt:
                continue
            innovation = z - predicted[0]
            variance = cov[0, 0] + self.variance(candidate)
            distance = innovation @ innovation / variance
            cost = distance + 2 * np.log(variance) - 2 * np.log(max(.1, candidate[2]))
            if distance <= self.params.gate**2 and (best is None or cost < best[0]):
                best = cost, candidate, z, innovation, variance
        if best is None:
            return None
        _, candidate, self.last, innovation, variance = best
        gain = cov[:, 0] / variance
        self.state = predicted + np.outer(gain, innovation)
        self.cov = cov - np.outer(gain, cov[0])
        self.frame = f
        return candidate


@register("ball.picker", "kalman")
class KalmanPicker(NearestPicker):
    """Keep an alternate hypothesis for a sudden turn until a second measurement supports it."""
    Params = KalmanParams

    def pick(self, cands, fps, width, ground=None, cuts=()):
        edges = sorted(cuts)
        out = {}
        for _, frames in groupby(sorted(cands), key=lambda f: bisect_right(edges, f)):
            shot = {f: cands[f] for f in frames}
            out.update(self.shot(shot, fps, width, ground))
        return out

    def shot(self, shot, fps, width, ground):
        points = self.places(shot, width, ground)
        ends = min(shot), max(shot)
        out, main, alternate = {}, None, None
        gap = self.params.max_gap_s * fps + 1
        for f, candidates in shot.items():
            moving = [c for c, xy in zip(candidates, points[f]) if not self.fixed(points, f, xy, fps, ends)]
            if not moving:
                continue
            seed = max(moving, key=lambda c: c[2])
            if main is None or f - main.frame > gap:
                main, alternate = Motion(f, seed, width, self.params), None
                out[f] = seed
            elif (match := main.update(f, moving, fps)) is not None:
                out[f], alternate = match, None
            elif alternate and (match := alternate[0].update(f, moving, fps)) is not None:
                main, start, first = alternate
                out[start], out[f], alternate = first, match, None
            else:
                alternate = Motion(f, seed, width, self.params), f, seed
        return out
