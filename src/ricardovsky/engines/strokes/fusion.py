"""Stroke spotting v2 (TLD-0016, #40): the rules of v1 plus the ball and the near racket from the objects file
(TLD-0011). Each cue falls back to v1's when its track is missing, so without an objects file this is v1.
- contact: where the ball's flight into the player and its flight out meet, between frames, near the racket head;
- forehand or backhand: the side of the body the ball is struck on;
- slice or topspin: the racket head's path through contact, not the wrist's."""
from dataclasses import dataclass

import numpy as np

from ricardovsky.engines.strokes.rules import RuleStrokeSpotter, StrokeParams
from ricardovsky.registry import register

HEAD = [0, 1, 3, 4]  # the racket's top, bottom (head base), left and right keypoints (racket/train.KEYPOINTS)


@dataclass(frozen=True)
class FusionParams(StrokeParams):
    valid_contacts: bool = False  # rank only physically plausible contacts
    search_s: float = 0.1  # contact: the ball's turn is looked for this far either side of the wrist-speed peak
    fit_frames: int = 6  # contact: ball points fitted on each side of the turn (at least 3)
    turn: float = 0.5  # contact: the ball's velocity changes by this share of its speed or more (a hit, not a pass)
    ball_speed: float = 3.0  # contact: the ball moves this fast on one side of the turn, torso lengths/s (not a ball lying still)
    fit_tol: float = 0.05  # contact: each side's points this close to its quadratic (rms, torso lengths): one ball, one flight
    reach: float = 1.5  # contact: the turn this close to the racket head, torso lengths
    wrist_reach: float = 2.5  # contact: or this close to the racket wrist when the racket is unseen
    ball_side: float = 0.3  # forehand: the ball this far to the racket side of the hips at contact (backhand: the other)
    head_conf: float = 0.3  # a racket keypoint below this confidence is unseen
    filled_racket: bool = False  # the racket the tracker filled (TLD-0028) counts as seen: off, the head's path flips
    # forehands to unknown on Indian Wells (a topspin finish can end with the head low; no slice labels to tune it on)


@register("strokes.spotter", "fusion")
class FusionStrokeSpotter(RuleStrokeSpotter):
    """Wrist and racket candidates, start and end; contact and class from the ball and the racket where seen."""

    Params = FusionParams

    def body(self, pose, hand, objects=None):
        """v1's tracks, plus ball and head: (frames, 2) image points, NaN where unseen, mirrored like the pose."""
        b = super().body(pose, hand)
        n, p = len(b.pts), self.params
        b.ball, b.head, b.meets = np.full((n, 2), np.nan), np.full((n, 2), np.nan), {}
        b.cuts = sorted(set(pose["id_switches"]) | set((objects or {}).get("cuts", [])))
        b.conf = np.zeros(n)
        b.uncertainty = {}
        for f, xy in enumerate((objects or {}).get("ball", [])[:n]):
            if xy is not None and xy[2] is not None:  # conf None: filled from a fit, not seen
                b.ball[f] = xy[:2]
                b.conf[f] = xy[2]
        for f, r in enumerate(((objects or {}).get("racket") or [])[:n]):
            kp = np.array(r["kp"], float)[HEAD] if r and not r.get("inferred") and (p.filled_racket or not r.get("tracked")) else None
            if kp is not None and (kp[:, 2] >= p.head_conf).sum() >= 2:
                b.head[f] = kp[kp[:, 2] >= p.head_conf, :2].mean(axis=0)
        if hand == "left":
            b.ball[:, 0], b.head[:, 0] = pose["width"] - b.ball[:, 0], pose["width"] - b.head[:, 0]
        return b

    def contact(self, b, c):
        m = self.meet(b, c)
        return (m[0], "ball") if m else super().contact(b, c)

    def meet(self, b, c):
        """(t in frames, (x, y)) where the ball turned at the racket near the wrist-speed peak c, or None. Every split
        of the ball's points within a quarter swing of c is tried: a quadratic x(t), y(t) through fit_frames points each side,
        meeting between the last point before and the first after; the split whose fits are closest wins. It counts
        only when the ball turned there and the meeting point is within reach of the racket."""
        if c in b.meets:
            return b.meets[c]
        p, seen = self.params, np.flatnonzero(np.isfinite(b.ball[:, 0]))
        a, e = getattr(b, "swing", (c-3, c+3))
        s_max, k, best = max(2, (e-a)//4), max(3, p.fit_frames), None
        group = np.searchsorted(b.cuts, c, side="right")
        seen = seen[np.searchsorted(b.cuts, seen, side="right") == group]
        times = []
        for split in range(c - s_max, c + s_max + 1):
            pre, post = seen[seen <= split][-k:], seen[seen > split][:k]
            candidate = self.candidate(b, c, pre, post, k, s_max, split)
            if candidate:
                times.append(float(candidate[1]))
                if best is None or candidate[0] < best[0]:
                    best = candidate
        b.meets[c] = None
        if best and self.plausible(b, c, *best[1:]):
            b.meets[c] = (round(float(best[1]), 2), best[2])
            if p.valid_contacts:
                b.uncertainty[c] = round((max(times) - min(times)) / b.fps, 4)
        return b.meets[c]

    def plausible(self, b, c, t, xy, va, vb):
        p = self.params
        fast = max(np.linalg.norm(va), np.linalg.norm(vb))
        turned = fast * p.fit_frames / b.torso[c] >= .2 and np.linalg.norm(va - vb) >= p.turn * fast
        return turned and self.at_racket(b, round(float(t)), xy)

    def flight(self, b, c, frames):
        # Trim at most one outlier, leaving at least four samples for checking residuals.
        q = np.polyfit(frames - c, b.ball[frames], 2)
        if self.params.valid_contacts and len(frames) >= 5:
            fit = np.column_stack([np.polyval(col, frames - c) for col in q.T])
            residual = np.linalg.norm(fit - b.ball[frames], axis=1)
            if residual.max() > self.params.fit_tol * b.torso[c]:
                frames = np.delete(frames, residual.argmax())
                q = np.polyfit(frames - c, b.ball[frames], 2)
        return q, self.rms(q, frames - c, b.ball[frames])

    def candidate(self, b, c, pre, post, k, s_max, s):
        p = self.params
        if len(pre) < 3 or len(post) < 3 or s - pre[0] > k + s_max or post[-1] - s > k + s_max:
            return None
        (qa, ra), (qb, rb) = (self.flight(b, c, frames) for frames in (pre, post))
        if max(ra, rb) / b.torso[c] > p.fit_tol:
            return None
        grid = np.arange(pre[-1], post[0] + 1e-9, 0.05) - c
        xa, xb = (np.stack([np.polyval(q[:, i], grid) for i in (0, 1)], -1) for q in (qa, qb))
        inside = np.abs(grid) <= s_max  # the meeting point too stays inside the swing search window
        if not inside.any():
            return None
        grid, xa, xb = grid[inside], xa[inside], xb[inside]
        i = int(np.argmin(np.linalg.norm(xa - xb, axis=1)))
        gap = float(np.linalg.norm(xa[i] - xb[i])) / b.torso[c]
        va, vb = (np.stack([np.polyval(np.polyder(q[:, j]), grid[i]) for j in (0, 1)]) for q in (qa, qb))
        t, xy = c + grid[i], (xa[i] + xb[i]) / 2
        if p.valid_contacts:
            if not self.plausible(b, c, t, xy, va, vb):
                return None
            gap += (ra + rb) / b.torso[c] + .05 * (1 - b.conf[np.r_[pre, post]].mean())
        return gap, t, xy, va, vb

    @staticmethod
    def rms(q, t, xy):
        """The rms distance of the points xy at times t from the quadratics q (3, 2)."""
        fit = np.stack([np.polyval(q[:, i], t) for i in (0, 1)], -1)
        return float(np.sqrt(np.mean(np.sum((fit - xy) ** 2, axis=1))))

    def at_racket(self, b, f, xy):
        """The point is within reach of the racket head seen within 2 frames of f, else of the racket wrist."""
        p, near = self.params, range(max(f - 2, 0), min(f + 3, len(b.head)))
        if p.valid_contacts:
            near = [g for g in near if not any(min(g, f) < cut <= max(g, f) for cut in b.cuts)]
        heads = [b.head[g] for g in near if np.isfinite(b.head[g, 0])]
        if heads:
            return min(np.linalg.norm(xy - h) for h in heads) / b.torso[f] <= p.reach
        return np.isfinite(b.racket[f, 0]) and np.linalg.norm(xy - b.racket[f]) / b.torso[f] <= p.wrist_reach

    def forehand(self, b, c):
        m = self.meet(b, c)
        if self.params.player_relative:
            from ricardovsky.engines.strokes.relative import forehand

            return forehand(b, c, m[1] if m else None, self.params.ball_side)
        if m and not b.front and not (hasattr(b, "measured") and np.isfinite(b.measured[c]).all() and
                                     np.linalg.norm(b.racket[c]-b.other[c]) < .35 * b.torso[c]):
            side = (m[1][0] - b.hips[c, 0]) / b.torso[c]
            if abs(side) > self.params.ball_side:
                return bool(side > 0)
        return super().forehand(b, c)

    def drop(self, b, c):
        """The racket head's fall through contact where it is seen at both ends (within 2 frames), else the wrist's."""
        ends = []
        for f in b.swing:
            seen = [g for g in range(max(f - 2, 0), min(f + 3, len(b.head))) if np.isfinite(b.head[g, 1])]
            ends.append(b.head[min(seen, key=lambda g: abs(g - f)), 1] if seen else np.nan)
        if np.isfinite(ends).all():
            return (ends[1] - ends[0]) / b.torso[c]
        return super().drop(b, c)
