"""The racket held in the hand (TLD-0028): the near racket's detections per frame in, the racket in every frame near
them out, filled where the detector missed it. numpy and scipy.

The racket is a rigid body held in the racket hand. What moves freely is its angle to the forearm (elbow -> wrist),
delta, and how long it looks, L (it shortens as the racket turns out of the picture's plane). The pose gives the forearm
in every frame. In 3D delta is bounded by the wrist's range (about +-100 degrees); on the picture, foreshortened, it can
still pass +-180, so it's unwrapped along the detections. delta(t), log L(t) and every point's place in the racket's
frame are fitted over each stretch of frames at once (the whole video is known, so both directions count), with a
penalty on their second difference: smooth, not slow. A stiffer fit first finds the wrong detections, and the fit
replaces them."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from ricardovsky.registry import Strategy, register

TOP, BOTTOM, HANDLE, LEFT, RIGHT = range(5)  # train.KEYPOINTS: head tip, head base, butt, head sides
ARM = {"right": (8, 10), "left": (7, 9)}  # COCO elbow, wrist


@dataclass(frozen=True)
class HeldParams:
    kp_conf: float = 0.3  # a detected keypoint below this confidence is unseen
    smooth: float = 0.05  # the weight of the second difference (at 25 fps; higher: smoother): the fit through the kept
    stiff: float = 2.0  # detections, and the stiffer one that finds the wrong detections first
    max_gap_s: float = 0.3  # a frame is filled only this close to a detection
    carry_s: float = 5.0  # maximum bracketed occlusion during arm motion, including slow motion
    huber: float = 0.3  # radians: an angle further than this from the fit counts less
    reject: float = 0.7  # radians: a detection further than this from the fit is wrong, and the fit replaces it


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(theta):
    """(n, 2, 2) rotations by theta: local (along the shaft, across it) -> picture."""
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


class RacketTracker(Strategy, ABC):
    """Use the same grip for detections and gap fills, after selection and motion fitting."""

    @abstractmethod
    def estimate(self, near, smooth, hand, fps, cuts):
        """Return physical racket estimates before the wrist constraint."""

    @staticmethod
    def hand_of(near, smooth):
        """Vote once per detection, across the clip, to avoid switching wrists on a two-handed stroke."""
        votes = {"right": 0, "left": 0}
        for r, joints in zip(near, smooth):
            if not r or not joints:
                continue
            dist = {h: np.hypot(*np.subtract(r[1][HANDLE][:2], joints[w][:2]))
                    for h, (_, w) in ARM.items() if w < len(joints) and joints[w]}
            if dist:
                votes[min(dist, key=dist.get)] += 1
        return max(votes, key=votes.get)

    def track(self, near, smooth, hand, fps, cuts=()):
        hand = hand or self.hand_of(near, smooth)
        wrist = ARM[hand][1]
        out = self.estimate(near, smooth, hand, fps, cuts)
        for r, joints in zip(out, smooth):
            if not r or not joints or wrist >= len(joints) or not joints[wrist]:
                continue
            x, y = joints[wrist][:2]
            if not np.isfinite([x, y]).all():
                continue
            # Keep the detector's head, handle confidence and fill flag. Copy the
            # list so the raw detections remain available for evaluation.
            kp = list(r["kp"])
            # Training labels mark the physical butt, which can protrude beyond the wrist.
            r["handle_estimate"], r["box_estimate"] = kp[HANDLE], r["box"]
            kp[HANDLE] = [x, y, kp[HANDLE][2]]
            r["kp"], r["wrist"] = kp, wrist
            cx, cy, w, h = r["box"]
            x0, x1 = min(cx - w / 2, x), max(cx + w / 2, x)
            y0, y1 = min(cy - h / 2, y), max(cy + h / 2, y)
            r["box"] = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
        return out


@register("racket.tracker", "held")
class HeldRacketTracker(RacketTracker):
    """track(near, smooth, hand, fps, cuts) -> per frame {box, kp, tracked} or None."""

    Params = HeldParams

    def estimate(self, near, smooth, hand, fps, cuts):
        """near: per frame (box [cx, cy, w, h], kp [[x, y, conf] x 5]) or None, the selector's choice; smooth: the pose
        file's smooth keypoints per frame; hand: "right", "left" or None (then the wrist that holds the detected
        handles); cuts: frames where a shot or the pose's id changes."""
        p, n = self.params, len(near)
        elbow, wrist = (np.array([f[j] if f and j < len(f) and f[j] else (np.nan, np.nan) for f in smooth[:n]]
                                 + [(np.nan, np.nan)] * (n - len(smooth)), float) for j in ARM[hand])
        phi = np.arctan2(*(wrist - elbow).T[::-1])  # the forearm's angle on the picture, NaN where unseen
        kp = np.full((n, 5, 3), np.nan)
        for f, r in enumerate(near):
            if r:
                kp[f] = r[1]
        # the axis from the head's bottom to its top: the detector's two surest points (the handle is its weakest)
        seen = (kp[:, [BOTTOM, TOP], 2] >= p.kp_conf).all(axis=1) & np.isfinite(phi)
        shaft = kp[:, TOP, :2] - kp[:, BOTTOM, :2]
        theta = np.arctan2(shaft[:, 1], shaft[:, 0])
        length = np.linalg.norm(shaft, axis=1)
        seen &= length > 1
        if seen.sum() < 2:
            return [self.out(r, False) for r in near]
        # every point from the wrist, in the racket's own frame (along the axis, across it) / L: near-constant while
        # the hand holds the handle, but the pose's wrist, the hand's angle and the head turning about the shaft move
        # them, so each is fitted per frame too, between the detections
        local = np.einsum("nji,nkj->nki", rot(np.nan_to_num(theta)), kp[:, :, :2] - wrist[:, None]) / np.maximum(length, 1)[:, None, None]
        delta, log_l, held, gap = self.fit_all(theta - phi, length, local, seen, np.isfinite(phi), cuts, fps)
        off = seen & ~(np.abs(wrap(theta - phi - delta)) <= p.reject)  # NaN delta: off too
        off &= ~self.long_runs(off, seen, round(p.max_gap_s * fps))  # detections off the fit for long: not held
        out = []                                                       # by the racket hand (a handover), kept as seen
        for f in range(n):
            if seen[f] and not off[f]:
                out.append(self.out(near[f], False))
            elif gap[f] and np.isfinite(delta[f]):
                out.append(self.filled(phi[f] + delta[f], np.exp(log_l[f]), wrist[f], held[f]))
            else:
                out.append(self.out(near[f], False) if near[f] and not seen[f] else None)
        self.carry(out, wrist, elbow, fps, cuts)
        return out

    def carry(self, out, wrist, elbow, fps, cuts):
        """Bridge longer misses for display only. Never use a projection as a new observation."""
        if self.params.carry_s <= 0:
            return
        grip = wrist.copy()
        # A wrist can hide behind the torso. Interpolate its elbow-relative
        # offset only across a short, bracketed absence with the elbow visible.
        for start, end in self.stretches(np.isfinite(elbow).all(1), cuts):
            known = np.flatnonzero(np.isfinite(wrist[start:end]).all(1)) + start
            for a, b in pairwise(known):
                if 1 < b - a <= round(0.8 * fps) + 1:
                    offsets = wrist[[a, b]] - elbow[[a, b]]
                    grip[a:b] = elbow[a:b] + np.linspace(*offsets, b - a, endpoint=False)
        posed = np.isfinite(grip - elbow).all(1)
        for start, end in self.stretches(posed, cuts):
            anchors = [f for f in range(start, end) if out[f] and not out[f]["tracked"]
                       and min(out[f]["kp"][k][2] for k in (TOP, BOTTOM)) >= self.params.kp_conf]
            if len(anchors) < 3:
                continue
            self.bridge(out, grip, elbow, anchors, start, end, fps)

    def bridge(self, out, grip, elbow, anchors, start, end, fps):
        """Require observations on both sides of long gaps. At shot edges carry for at most 0.75 s."""
        edge = round(min(0.75, self.params.carry_s) * fps)
        first, last = anchors[0], anchors[-1]

        def shape(i):
            return self.shape(out, grip, anchors, i, fps)

        if first > start:
            self.project(out, grip, elbow, first, first, range(max(start, first - edge), first), shape(0))
        for i, (a, b) in enumerate(pairwise(anchors)):
            if 1 < b - a <= round(self.params.carry_s * fps) + 1:
                self.project(out, grip, elbow, a, b, range(a + 1, b), shape(i), shape(i + 1))
        if last < end - 1:
            self.project(out, grip, elbow, last, last, range(last + 1, min(end, last + edge + 1)), shape(-1))

    @staticmethod
    def shape(out, grip, anchors, i, fps):
        """Reject a lone shaft pointing in a different direction from nearby detections in this shot."""
        i %= len(anchors)
        frame = anchors[i]
        nearby = [frame] + [f for f in anchors[max(i - 4, 0):i + 5] if 0 < abs(f - frame) <= fps / 2]
        shapes = [np.asarray(out[f]["kp"])[:, :2] - grip[f] for f in nearby]
        tips = np.array([s[TOP] for s in shapes])
        median = np.median(tips, axis=0)
        if len(shapes) >= 4 and np.dot(tips[0], median) < 0.5 * np.linalg.norm(tips[0]) * np.linalg.norm(median):
            return shapes[np.argmin(np.linalg.norm(tips - median, axis=1))]
        return shapes[0]

    @staticmethod
    def project(out, grip, elbow, a, b, frames, left, right=None):
        """Rotate the racket with the forearm and interpolate the shaft angle along the short arc.
        Dampen rotation when the forearm points into the camera and its direction becomes unstable."""
        missing = [f for f in frames if out[f] is None]
        if not missing:
            return
        idx = np.array([a, *missing, b])
        arm = grip[idx] - elbow[idx]
        lengths = np.linalg.norm(arm, axis=1)
        scale = max(np.median(lengths), 1)
        motion = np.linalg.norm(np.ptp(grip[idx], axis=0))
        if len(idx) > 7 and motion < 0.25 * scale and np.linalg.norm(np.ptp(arm, axis=0)) < 0.25 * scale:
            return
        pts = np.array([left, left if right is None else right])
        pts[:, HANDLE] = 0
        theta = np.arctan2(pts[:, TOP, 1], pts[:, TOP, 0])
        local = pts @ rot(theta)
        # The model sometimes exchanges left and right. Keep the head from
        # collapsing as the two side points pass through each other.
        if np.prod(local[:, LEFT, 1] - local[:, RIGHT, 1]) < 0:
            local[1, [LEFT, RIGHT]] = local[1, [RIGHT, LEFT]]
        t = (np.array(missing) - a) / (b - a) if a != b else np.zeros(len(missing))
        phi = np.arctan2(arm[:, 1], arm[:, 0])
        baseline = phi[0] + t * wrap(phi[-1] - phi[0])
        turn = wrap(phi[1:-1] - baseline)
        weight = np.minimum(1, lengths[1:-1] / scale)
        angle = theta[0] + t * wrap(theta[1] - theta[0]) + weight * np.clip(turn, -np.pi / 2, np.pi / 2)
        shapes = local[0] + t[:, None, None] * (local[1] - local[0])
        for f, direction, shape in zip(missing, angle, shapes):
            r = HeldRacketTracker.filled(direction, 1, grip[f], shape)
            r["inferred"] = True
            for q in r["kp"]:
                q[2] = 0.15  # below measurement thresholds
            out[f] = r

    def fit_all(self, delta_seen, length, local, seen, posed, cuts, fps):
        """Per frame, over each stretch with at least 2 detections: the angle to the forearm, log L, every point in the
        racket's frame, and whether the frame lies between detections close enough to fill."""
        p, n = self.params, len(seen)
        delta, log_l, gap, held = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool), np.full((n, 5, 2), np.nan)
        for a, b in self.stretches(posed, cuts):
            obs = seen[a:b]
            if obs.sum() < 2:
                continue
            # unwrapped along the detections: on the picture (foreshortened) the racket's angle to the forearm can pass
            # +-180 degrees, and a fit through a wrap jump would swing the racket the wrong way round
            y = np.zeros(b - a)
            y[obs] = np.unwrap(wrap(delta_seen[a:b][obs]))
            delta[a:b] = self.fit(y, obs, fps, p.huber, p.reject)
            obs = obs & (np.abs(wrap(delta_seen[a:b] - delta[a:b])) <= p.reject)  # the rest: only the kept detections
            if obs.sum() < 2:
                continue
            log_l[a:b] = self.fit(np.log(np.where(obs, length[a:b], 1.0)), obs, fps, np.inf, np.inf)
            for k, i in np.ndindex(5, 2):
                held[a:b, k, i] = self.fit(np.where(obs, local[a:b, k, i], 0.0), obs, fps, p.huber, np.inf)
            gap[a:b] = self.between(obs, round(p.max_gap_s * fps))
        return delta, log_l, held, gap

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
        """x minimising sum over the observed frames of w (x - y)^2 + lam * sum (second difference of x)^2. First
        stiff: Huber weights w from the residuals (a few reweighting rounds), and the observations further than reject
        from it get w = 0. Then the last round at the light smoothness, which a lone wrong detection can't bend (a light
        fit alone would pass through it). y and x per frame of one stretch."""
        from scipy import sparse
        from scipy.sparse.linalg import spsolve

        n = len(y)
        if n < 3:
            return np.where(obs, y, np.nanmean(y[obs]))
        d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
        rough = (d2.T @ d2) * (fps / 25) ** 3  # the same smoothness in time at any frame rate
        w, target = obs.astype(float), np.where(obs, y, 0.0)
        for _ in range(5):
            x = spsolve((sparse.diags(w) + self.params.stiff * rough).tocsc(), w * target)
            r = np.abs(np.where(obs, y - x, 0.0))
            w = np.where(obs, np.where(r <= huber, 1.0, huber / np.maximum(r, 1e-9)), 0.0)
        w[r > reject] = 0.0  # a wrong detection counts for nothing
        return spsolve((sparse.diags(w) + self.params.smooth * rough).tocsc(), w * target)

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
    def filled(theta, length, wrist, local):
        pts = wrist + (rot(np.array([theta]))[0] @ (local * length).T).T
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        return {"box": [*((lo + hi) / 2).round(1).tolist(), *(hi - lo).round(1).tolist()],
                "kp": [[*pt.round(1).tolist(), 0.5] for pt in pts],
                "tracked": True}

    @staticmethod
    def out(r, tracked):
        return None if r is None else {"box": r[0], "kp": r[1], "tracked": tracked}


@dataclass(frozen=True)
class InterpParams:
    max_gap_s: float = 0.3  # a frame is filled only this close to a detection on both sides


@register("racket.tracker", "interp")
class InterpRacketTracker(RacketTracker):
    """The selector's choice per frame, each point filled on a straight line between the detections around a gap
    (TLD-0028's baseline: as good as held on RacketVision's slow frames, cuts the corner of a fast swing)."""

    Params = InterpParams

    def estimate(self, near, smooth, hand, fps, cuts):
        k, cut = round(self.params.max_gap_s * fps), set(cuts)
        seen = [f for f, r in enumerate(near) if r]
        out = [HeldRacketTracker.out(r, False) for r in near]
        for a, b in pairwise(seen):
            if 1 < b - a <= k and not any(a < c <= b for c in cut):
                ka, kb = np.array(near[a][1], float), np.array(near[b][1], float)
                for f in range(a + 1, b):
                    pts = ka[:, :2] + (kb[:, :2] - ka[:, :2]) * (f - a) / (b - a)
                    lo, hi = pts.min(axis=0), pts.max(axis=0)
                    out[f] = {"box": [*((lo + hi) / 2).round(1).tolist(), *(hi - lo).round(1).tolist()],
                              "kp": [[*pt.round(1).tolist(), 0.5] for pt in pts], "tracked": True}
        return out


@dataclass(frozen=True)
class NoParams:
    pass


@register("racket.tracker", "none")
class NoRacketTracker(RacketTracker):
    """The selector's choice per frame, nothing filled (before TLD-0028)."""

    Params = NoParams

    def estimate(self, near, smooth, hand, fps, cuts):
        return [HeldRacketTracker.out(r, False) for r in near]
