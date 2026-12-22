"""Stroke spotting, stage 1 (TLD-0010): rules on the near player's keypoints, no training.
A pose file (contract v1) and the player's hand in; strokes [{type, start_s, contact_s, end_s, score}] out.

Image coordinates: x right, y down. Resolve anatomical side at contact.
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
    player_relative: bool = True
    min_speed: float = 8.0  # retained for old configurations and learned features
    wrist_travel: float = 1.15  # minimum path excursion in torso lengths
    head_travel: float = 1.8  # head excursion relative to hips
    overhead: float = 0.5  # serve: the racket wrist this far above the shoulders at contact (the nose is unseen from behind)
    toss: float = 0.5  # serve: the other wrist this far above the shoulders earlier
    fh_spread: float = 0.7  # forehand: the racket wrist this far to the racket side of the other wrist
    # Legacy time settings remain readable for old configs and learned models.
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
    """Detect wrist and racket swings and refine impact with measured ball reversals."""

    Params = StrokeParams

    def detect(self, pose, hand="right", objects=None):
        if not pose["smooth"]:
            return []
        b, p = self.body(pose, hand, objects), self.params
        fps = b.fps
        from ricardovsky.engines.strokes.swing import (
            candidates,
            measured_heads,
            reversal,
        )

        b.measured = measured_heads(pose, hand, objects)
        b.hand, b.width, b.view = hand, pose["width"], pose.get("viewpoint")
        b.rackets = (objects or {}).get("racket") or []
        b.fh_spread = p.fh_spread
        out = []
        previous = 0
        for a, c, e, extent, source in candidates(b, p):
            b.previous = max(previous, max((cut for cut in b.cuts if cut <= a), default=0))
            previous = e
            b.source = source
            b.swing = (a, e)
            impact = reversal(objects, b, hand, pose["width"])
            if impact is not None:
                c = impact
            kind = self.classify(b, c)
            start = self.serve_start(b, c) if kind == "serve" else self.split_step(b, c)
            t, source = (c, "ball") if impact is not None else self.contact(b, c)
            out.append({"type": kind, "start_s": round(int(start) / fps, 3), "contact_s": round(t / fps, 3),
                        "end_s": round(e / fps, 3), "score": round(extent, 2),
                        "contact_from": source})
            if c in getattr(b, "uncertainty", {}):
                out[-1]["contact_spread_s"] = b.uncertainty[c]
        return out

    def contact(self, b, c):
        """(contact time in frames, what it came from): here the wrist-speed peak; the fusion spotter's can be from
        the ball, and fractional."""
        return int(c), getattr(b, "source", "wrist")

    @staticmethod
    def body(pose, hand, objects=None):
        """The tracks the rules read, normalized to the dominant hand: racket and other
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
        b.front = pose.get("viewpoint") == "front"
        b.cuts = sorted(set(cuts) | set((objects or {}).get("cuts", [])))
        b.v = np.fmax(speed(b.racket, b.fps, b.torso, cuts), speed(b.other, b.fps, b.torso, cuts))
        return b

    def classify(self, b, c):
        """The stroke at contact frame c."""
        p = self.params
        a, e = b.swing
        seen = np.isfinite(b.racket[a:e + 1, 1]).mean()
        # serve: the racket wrist high at contact, and the other arm raised (the toss) earlier
        near = slice((a+c)//2, (c+e)//2+1)
        above = ((b.shoulders[near, 1] - b.racket[near, 1]) / b.torso[near] > p.overhead).any()
        toss = slice(b.previous, c)
        tossed = ((b.shoulders[toss, 1] - b.other[toss, 1]) / b.torso[toss] > p.toss).any()
        ankles = b.pts[c, [L_ANK, R_ANK], 1]
        if seen < p.min_seen or (above and not tossed):
            return "unknown"  # unseen, or an overhead
        if above:
            return "serve"
        fh = self.forehand(b, c)
        if fh is None:
            return "unknown"
        if np.isfinite(ankles).all() and (ankles < p.near_net * b.height).all():
            return "unknown"  # near the net: a volley
        drop = self.drop(b, c)
        if np.isnan(drop) or 0 < drop < p.slice_drop:
            return "unknown"  # a flat path: too close to call slice or topspin
        return ("forehand" if fh else "backhand") + ("_slice" if drop >= p.slice_drop else "")

    def forehand(self, b, c):
        """Return True for forehand, False for backhand or None for unresolved side."""
        if self.params.player_relative:
            from ricardovsky.engines.strokes.relative import forehand

            return forehand(b, c)
        side = (b.racket[c, 0] - b.other[c, 0]) / b.torso[c]
        if b.front:
            side = -side
        return None if np.isnan(side) else bool(side > self.params.fh_spread)

    def drop(self, b, c):
        """How far the racket wrist falls through contact, torso lengths (> 0: down, y is down); NaN when unseen."""
        sb, sa = b.swing
        path = b.measured if b.source == "racket" else b.racket
        return (path[sa, 1] - path[sb, 1]) / b.torso[c]

    def split_step(self, b, c):
        """The last landing of a hop: a local low point of the hips (largest y) in the window before contact."""
        p = self.params
        a, e = b.previous, b.swing[0]
        y = b.hips[a:e, 1] / b.torso[a:e]
        if len(y) < 3 or np.isnan(y).any():
            return e
        from scipy.signal import find_peaks

        lows, _ = find_peaks(y, prominence=p.split_dip)
        return a + int(lows[-1]) if len(lows) else e

    def serve_start(self, b, c):
        """The toss starts: the tossing wrist's lowest point before it rises above the shoulder."""
        a = b.previous
        up = np.flatnonzero(b.other[a:c, 1] < b.shoulders[a:c, 1])
        if not len(up) or not np.isfinite(b.other[a:a + up[0] + 1, 1]).any():
            return b.swing[0]
        y = b.other[a:a + up[0] + 1, 1][::-1]  # reversed: the last frame at the lowest point, when the rise begins
        return a + len(y) - 1 - int(np.nanargmax(y))


def speed(xy, fps, torso, cuts):
    """|d xy / dt| in torso lengths/s, central difference; NaN next to a cut or a gap."""
    v = np.full(len(xy), np.nan)
    v[1:-1] = np.linalg.norm(xy[2:] - xy[:-2], axis=1) * fps / 2 / torso[1:-1]
    for c in cuts:
        v[max(c - 1, 0):c + 1] = np.nan
    return v
