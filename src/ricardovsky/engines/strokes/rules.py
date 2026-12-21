"""Stroke spotting, stage 1 (TLD-0010): rules on the near player's keypoints, no training.
A pose file (contract v1) and the player's hand in; strokes [{type, start_s, contact_s, end_s, score}] out.

Image coordinates: x right, y down, the near player seen from behind, so his right is the image's right.
Lengths are in torso lengths (shoulder midpoint to hip midpoint) so zoom drops out."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ricardovsky.engines.strokes.base import TYPES, StrokeSpotter
from ricardovsky.registry import register

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP, L_ANK, R_ANK = 5, 6, 9, 10, 11, 12, 15, 16
__all__ = ["TYPES", "RuleStrokeSpotter", "StrokeParams"]


@dataclass(frozen=True)
class StrokeParams:
    min_speed: float = 8.0  # contact: peak speed of the faster wrist, torso lengths/s
    overhead: float = 0.5  # serve: the racket wrist this far above the shoulders at contact (the nose is unseen from behind)
    toss: float = 0.5  # serve: the other wrist this far above the shoulders earlier
    fh_spread: float = 0.7  # forehand: the racket wrist this far to the racket side of the other wrist
    min_gap_s: float = 0.8  # contact: shortest time between two strokes
    before_s: float = 0.6  # the window read around contact
    after_s: float = 0.4
    swing_s: float = 0.2  # slice vs topspin: wrist height change from this long before contact to this long after
    slice_drop: float = 0.15  # slice: the wrist ends at least this much lower (torso lengths); topspin: it rises
    near_net: float = 0.55  # unknown: both ankles above this share of the frame height (a volley, roughly)
    min_seen: float = 0.7  # unknown: the racket wrist seen in less than this share of the window
    split_min_s: float = 0.3  # start: the split step lands this long or more before contact,
    split_max_s: float = 1.5  # and at most this long before
    split_dip: float = 0.03  # start: the landing dip of the hips, torso lengths
    toss_max_s: float = 2.5  # serve start: look this far back for the toss
    end_speed: float = 2.0  # end: the racket wrist slows below this after contact, torso lengths/s
    end_max_s: float = 1.0
    start_fallback_s: float = 1.0
    end_fallback_s: float = 0.6


@register("strokes.spotter", "rules")
class RuleStrokeSpotter(StrokeSpotter):
    """Contacts at wrist-speed peaks; rules on the body around each for the class, its start (split step or toss) and
    end (follow-through)."""

    Params = StrokeParams

    def detect(self, pose, hand="right", objects=None):
        """objects: unused here (the fusion spotter reads it)."""
        if not pose["smooth"]:
            return []
        b, p = self.body(pose, hand, objects), self.params
        fps = b.fps
        # here, not at the top: the catalog stays cheap (the app has no scipy)
        from scipy.signal import find_peaks

        peaks, _ = find_peaks(np.nan_to_num(b.v), height=p.min_speed, distance=max(1, round(p.min_gap_s * fps)))
        out = []
        for c in peaks:
            kind = self.classify(b, c)
            start = self.serve_start(b, c) if kind == "serve" else self.split_step(b, c)
            t, source = self.contact(b, c)
            out.append({"type": kind, "start_s": round(int(start) / fps, 3), "contact_s": round(t / fps, 3),
                        "end_s": round(int(self.follow_through(b, c)) / fps, 3), "score": round(float(b.v[c]), 2),
                        "contact_from": source})
            if c in getattr(b, "uncertainty", {}):
                out[-1]["contact_spread_s"] = b.uncertainty[c]
        return out

    def contact(self, b, c):
        """(contact time in frames, what it came from): here the wrist-speed peak; the fusion spotter's can be from
        the ball, and fractional."""
        return int(c), "wrist"

    @staticmethod
    def body(pose, hand, objects=None):
        """The tracks the rules read, mirrored for a left-hander (his forehand is on the image's left): racket and other
        wrist, shoulder and hip midpoints, torso length per frame, the faster wrist's speed v (two-handed backhands)."""
        pts = np.array([[p if p is not None else (np.nan, np.nan) for p in f] for f in pose["smooth"]], float)
        cuts = pose["id_switches"]
        if hand == "left":
            pts[..., 0] = pose["width"] - pts[..., 0]
            pts = pts[:, [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
        b = SimpleNamespace(pts=pts, fps=pose["fps"], height=pose["height"], racket=pts[:, R_WR], other=pts[:, L_WR],
                            shoulders=pts[:, [L_SH, R_SH]].mean(axis=1), hips=pts[:, [L_HIP, R_HIP]].mean(axis=1))
        torso = np.linalg.norm(b.shoulders - b.hips, axis=1)
        torso = np.where(torso > 1, torso, np.nan)
        torso_ref = np.nanmedian(torso) if np.isfinite(torso).any() else 1.0
        b.torso = np.where(np.isnan(torso), torso_ref, torso)
        b.v = np.fmax(speed(b.racket, b.fps, b.torso, cuts), speed(b.other, b.fps, b.torso, cuts))
        return b

    def classify(self, b, c):
        """The stroke at contact frame c."""
        p, frame = self.params, lambda s: round(s * b.fps)
        a, e = max(c - frame(p.before_s), 0), min(c + frame(p.after_s), len(b.pts) - 1)
        seen = np.isfinite(b.racket[a:e + 1, 1]).mean()
        # serve: the racket wrist high at contact, and the other arm raised (the toss) earlier
        near = slice(max(c - frame(0.15), 0), c + frame(0.15) + 1)
        above = ((b.shoulders[near, 1] - b.racket[near, 1]) / b.torso[near] > p.overhead).any()
        toss = slice(max(c - frame(p.toss_max_s), 0), max(c - frame(0.3), 1))
        tossed = ((b.shoulders[toss, 1] - b.other[toss, 1]) / b.torso[toss] > p.toss).any()
        fh = self.forehand(b, c)
        ankles = b.pts[c, [L_ANK, R_ANK], 1]
        if seen < p.min_seen or fh is None or (above and not tossed):
            return "unknown"  # unseen, or an overhead
        if above:
            return "serve"
        if np.isfinite(ankles).all() and (ankles < p.near_net * b.height).all():
            return "unknown"  # near the net: a volley
        drop = self.drop(b, c)
        if np.isnan(drop) or 0 < drop < p.slice_drop:
            return "unknown"  # a flat path: too close to call slice or topspin
        return ("forehand" if fh else "backhand") + ("_slice" if drop >= p.slice_drop else "")

    def forehand(self, b, c):
        """True, False, or None when the wrists are unseen: a two-handed backhand has the wrists together, a forehand
        has them far apart."""
        side = (b.racket[c, 0] - b.other[c, 0]) / b.torso[c]
        return None if np.isnan(side) else bool(side > self.params.fh_spread)

    def drop(self, b, c):
        """How far the racket wrist falls through contact, torso lengths (> 0: down, y is down); NaN when unseen."""
        frame, p = lambda s: round(s * b.fps), self.params
        sb, sa = max(c - frame(p.swing_s), 0), min(c + frame(p.swing_s), len(b.pts) - 1)
        return (b.racket[sa, 1] - b.racket[sb, 1]) / b.torso[c]

    def split_step(self, b, c):
        """The last landing of a hop: a local low point of the hips (largest y) in the window before contact."""
        p, fps = self.params, b.fps
        a, e = max(c - round(p.split_max_s * fps), 0), max(c - round(p.split_min_s * fps), 0)
        y = b.hips[a:e, 1] / b.torso[a:e]
        if len(y) < 3 or np.isnan(y).any():
            return max(c - round(p.start_fallback_s * fps), 0)
        from scipy.signal import find_peaks

        lows, _ = find_peaks(y, prominence=p.split_dip)
        return a + int(lows[-1]) if len(lows) else max(c - round(p.start_fallback_s * fps), 0)

    def serve_start(self, b, c):
        """The toss starts: the tossing wrist's lowest point before it rises above the shoulder."""
        p, fps = self.params, b.fps
        a = max(c - round(p.toss_max_s * fps), 0)
        up = np.flatnonzero(b.other[a:c, 1] < b.shoulders[a:c, 1])
        if not len(up) or not np.isfinite(b.other[a:a + up[0] + 1, 1]).any():
            return max(c - round(p.start_fallback_s * fps), 0)
        y = b.other[a:a + up[0] + 1, 1][::-1]  # reversed: the last frame at the lowest point, when the rise begins
        return a + len(y) - 1 - int(np.nanargmax(y))

    def follow_through(self, b, c):
        """The first frame after contact where the racket wrist has slowed down."""
        p, v = self.params, b.v
        a, e = c + 2, min(c + round(p.end_max_s * b.fps), len(v))
        slow = np.flatnonzero(v[a:e] < p.end_speed)
        return a + int(slow[0]) if len(slow) else min(c + round(p.end_fallback_s * b.fps), len(v) - 1)


def speed(xy, fps, torso, cuts):
    """|d xy / dt| in torso lengths/s, central difference; NaN next to a cut or a gap."""
    v = np.full(len(xy), np.nan)
    v[1:-1] = np.linalg.norm(xy[2:] - xy[:-2], axis=1) * fps / 2 / torso[1:-1]
    for c in cuts:
        v[max(c - 1, 0):c + 1] = np.nan
    return v
