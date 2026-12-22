"""Retain physical measurements, including the handle and original bounding box."""
import numpy as np

from ricardovsky.engines.between import between, same_racket
from ricardovsky.engines.racket.track import NoRacketTracker
from ricardovsky.registry import register


@register("racket.tracker", "measured")
class MeasuredRacketTracker(NoRacketTracker):
    @staticmethod
    def hand_of(near, smooth):
        # With no declared dominant hand, either wrist may match in each frame.
        return None

    def track(self, near, smooth, hand, fps, cuts=()):
        return self.estimate(near, smooth, hand, fps, cuts)

    @staticmethod
    def between(rows, stride, cuts):
        """The racket on the frames the detector skipped, marked tracked: an estimate, never a measurement."""
        unseen = [[np.nan] * 3] * 5, [np.nan] * 4
        kp = np.array([r["kp"] if r else unseen[0] for r in rows], float).reshape(-1, 5, 3)
        box = np.array([r["box"] if r else unseen[1] for r in rows], float).reshape(-1, 2, 2)
        xy = between(np.concatenate([kp[..., :2], box], axis=1), stride, cuts, same_racket)
        conf = np.minimum(kp[:, :, 2], np.roll(kp[:, :, 2], -stride, axis=0))  # the less sure of the two
        out = list(rows)
        for f in np.flatnonzero(np.isfinite(xy).all(axis=(1, 2))):
            if f % stride:
                c = conf[f - f % stride]
                out[f] = {"box": xy[f, 5:].round(1).ravel().tolist(), "tracked": True,
                          "kp": [[*p, s] for p, s in zip(xy[f, :5].round(2).tolist(), c.tolist())]}
        return out
