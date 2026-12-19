"""The racket held in the hand (TLD-0028): the near racket's detections per frame in, the racket in every frame near
them out, filled where the detector missed it. numpy and scipy.

The racket is a rigid body hanging from the racket-hand wrist. What moves freely is its angle to the forearm
(elbow -> wrist), delta, and how long it looks, L (it shortens as the racket turns out of the picture's plane). The pose
gives the forearm in every frame, and delta is bounded by the wrist's range (about +-100 degrees), so it never wraps:
no unwrapping across a gap, however fast the swing. delta(t) and log L(t) are fitted over each stretch of frames at once
(the whole video is known, so both directions count), with a penalty on their second difference: smooth, not slow.
Huber weights let a wrong detection count little, and one far from the fit is replaced by the fit."""
from dataclasses import dataclass

import numpy as np

from ricardovsky.registry import Strategy, register

TOP, BOTTOM, HANDLE, LEFT, RIGHT = range(5)  # train.KEYPOINTS: head tip, head base, butt, head sides
ARM = {"right": (8, 10), "left": (7, 9)}  # COCO elbow, wrist


@dataclass(frozen=True)
class HeldParams:
    kp_conf: float = 0.3  # a detected keypoint below this confidence is unseen
    smooth: float = 2.0  # the weight of the angle's and length's second difference (at 25 fps; higher: smoother)
    max_gap_s: float = 0.3  # a frame is filled only this close to a detection
    huber: float = 0.3  # radians: an angle further than this from the fit counts less
    reject: float = 0.7  # radians: a detection further than this from the fit is wrong, and the fit replaces it


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(theta):
    """(n, 2, 2) rotations by theta: local (along the shaft, across it) -> picture."""
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


@register("racket.tracker", "held")
class HeldRacketTracker(Strategy):
    """track(near, smooth, hand, fps, cuts) -> per frame {box, kp, tracked} or None."""

    Params = HeldParams

    def track(self, near, smooth, hand, fps, cuts=()):
        """near: per frame (box [cx, cy, w, h], kp [[x, y, conf] x 5]) or None, the selector's choice; smooth: the pose
        file's smooth keypoints per frame; hand: "right", "left" or None (then the wrist that holds the detected
        handles); cuts: frames where a shot or the pose's id changes."""
        p, n = self.params, len(near)
        hand = hand or self.hand_of(near, smooth)
        elbow, wrist = (np.array([f[j] if f and j < len(f) and f[j] else (np.nan, np.nan) for f in smooth[:n]]
                                 + [(np.nan, np.nan)] * (n - len(smooth)), float) for j in ARM[hand])
        phi = np.arctan2(*(wrist - elbow).T[::-1])  # the forearm's angle on the picture, NaN where unseen
        kp = np.full((n, 5, 3), np.nan)
        for f, r in enumerate(near):
            if r:
                kp[f] = r[1]
        seen = (kp[:, [HANDLE, TOP], 2] >= p.kp_conf).all(axis=1) & np.isfinite(phi)
        shaft = kp[:, TOP, :2] - kp[:, HANDLE, :2]
        theta = np.arctan2(shaft[:, 1], shaft[:, 0])
        length = np.linalg.norm(shaft, axis=1)
        seen &= length > 1
        if seen.sum() < 2:
            return [self.out(r, False) for r in near]
        shape, grip = self.shape(kp, theta, length, wrist, seen)
        delta, log_l, gap = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)
        for a, b in self.stretches(np.isfinite(phi), cuts):
            obs = seen[a:b]
            if obs.sum() >= 2:
                delta[a:b] = self.fit(wrap(theta[a:b] - phi[a:b]), obs, fps, p.huber, p.reject)
                log_l[a:b] = self.fit(np.log(np.where(obs, length[a:b], 1.0)), obs, fps, np.inf, np.inf)
                gap[a:b] = self.between(obs, round(p.max_gap_s * fps))
        off = seen & ~(np.abs(wrap(theta - phi - delta)) <= p.reject)  # NaN delta: off too
        off &= ~self.long_runs(off, seen, round(p.max_gap_s * fps))  # detections off the fit for long: not held
        out = []                                                       # by the racket hand (a handover), kept as seen
        for f in range(n):
            if seen[f] and not off[f]:
                out.append(self.out(near[f], False))
            elif gap[f] and np.isfinite(delta[f]):
                out.append(self.filled(phi[f] + delta[f], np.exp(log_l[f]), wrist[f], shape, grip))
            else:
                out.append(self.out(near[f], False) if near[f] and not seen[f] else None)
        return out

    def shape(self, kp, theta, length, wrist, seen):
        """The racket's points in its own frame, (along, across) / L, and the grip's offset from the wrist, (along,
        across) / L: medians over the confident detections. ponytail: one shape per video, so a racket turning about its
        shaft (the head's width changing) is drawn at its median width."""
        r_inv = np.transpose(rot(theta[seen]), (0, 2, 1))
        local = np.einsum("nij,nkj->nki", r_inv, kp[seen, :, :2] - kp[seen, HANDLE, None, :2]) / length[seen, None, None]
        ok = kp[seen, :, 2] >= self.params.kp_conf
        shape = np.array([np.median(local[ok[:, k], k], axis=0) if ok[:, k].any() else (np.nan, np.nan) for k in range(5)])
        shape[[LEFT, RIGHT], 1] = np.sign(shape[[LEFT, RIGHT], 1]) * np.abs(shape[[LEFT, RIGHT], 1]).mean()  # symmetric
        g = np.einsum("nij,nj->ni", r_inv, kp[seen, HANDLE, :2] - wrist[seen]) / length[seen, None]
        return shape, np.median(g[np.isfinite(g).all(axis=1)], axis=0) if np.isfinite(g).any() else np.zeros(2)

    @staticmethod
    def hand_of(near, smooth):
        """The hand whose wrist the near racket's handle is nearest more often."""
        votes = {"right": 0, "left": 0}
        for r, j in zip(near, smooth):
            if r and j and j[ARM["right"][1]] and j[ARM["left"][1]]:
                d = {h: np.hypot(*np.subtract(r[1][HANDLE][:2], j[ARM[h][1]])) for h in votes}
                votes[min(d, key=d.get)] += 1
        return max(votes, key=votes.get)

    @staticmethod
    def stretches(ok, cuts):
        """[(start, end)] runs of frames with the forearm seen, split at the cuts."""
        cut, out, start = set(cuts), [], None
        for f, good in enumerate([*ok, False]):
            if start is not None and (not good or f in cut):
                out.append((start, f))
                start = None
            if good and start is None:
                start = f
        return out

    def fit(self, y, obs, fps, huber, reject):
        """x minimising sum over the observed frames of w (x - y)^2 + lam * sum (second difference of x)^2, with Huber
        weights w from the residuals (a few reweighting rounds), then a last round without the observations further
        than reject from the fit. y and x per frame of one stretch."""
        from scipy import sparse
        from scipy.sparse.linalg import spsolve

        n = len(y)
        lam = self.params.smooth * (fps / 25) ** 3  # the same smoothness in time at any frame rate
        if n < 3:
            return np.where(obs, y, np.nanmean(y[obs]))
        d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
        penalty = lam * (d2.T @ d2)
        w = obs.astype(float)
        target = np.where(obs, y, 0.0)
        x = target
        for i in range(6):
            x = spsolve((sparse.diags(w) + penalty).tocsc(), w * target)
            r = np.abs(np.where(obs, y - x, 0.0))
            w = np.where(obs, np.where(r <= huber, 1.0, huber / np.maximum(r, 1e-9)), 0.0)
            if i == 4:
                w[r > reject] = 0.0  # the last round: a wrong detection counts for nothing
        return x

    @staticmethod
    def long_runs(off, seen, k):
        """True on the off detections of a run of k or more in a row (counting only the frames with a detection)."""
        out, run = np.zeros(len(off), bool), []
        for f in [*np.flatnonzero(seen), None]:
            if f is not None and off[f]:
                run.append(f)
                continue
            if len(run) >= k:
                out[run] = True
            run = []
        return out

    @staticmethod
    def between(seen, k):
        """True where a confident detection lies within k frames before and within k frames after: filled between
        detections, never extrapolated past the last one."""
        n, idx = len(seen), np.flatnonzero(seen)
        before = np.full(n, -10 ** 9)
        after = np.full(n, 10 ** 9)
        before[idx] = idx
        after[idx] = idx
        before = np.maximum.accumulate(before)
        after = np.minimum.accumulate(after[::-1])[::-1]
        f = np.arange(n)
        return (f - before <= k) & (after - f <= k)

    @staticmethod
    def filled(theta, length, wrist, shape, grip):
        r = rot(np.array([theta]))[0]
        g = wrist + r @ grip * length
        pts = g + (r @ (np.nan_to_num(shape) * length).T).T
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        return {"box": [*((lo + hi) / 2).round(1).tolist(), *(hi - lo).round(1).tolist()],
                "kp": [[*pt.round(1).tolist(), 0.0 if np.isnan(shape[k, 0]) else 0.5] for k, pt in enumerate(pts)],
                "tracked": True}

    @staticmethod
    def out(r, tracked):
        return None if r is None else {"box": r[0], "kp": r[1], "tracked": tracked}


@dataclass(frozen=True)
class NoParams:
    pass


@register("racket.tracker", "none")
class NoRacketTracker(Strategy):
    """The selector's choice per frame, nothing filled (before TLD-0028)."""

    Params = NoParams

    def track(self, near, smooth, hand, fps, cuts=()):
        return [HeldRacketTracker.out(r, False) for r in near]
