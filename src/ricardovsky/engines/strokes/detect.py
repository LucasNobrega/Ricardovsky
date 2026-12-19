"""Stroke spotting, stage 1 (TLD-0010): rules on the near player's keypoints, no training.
A pose file (contract v1) and the player's hand in; strokes [{type, start_s, contact_s, end_s, score}] out.

Image coordinates: x right, y down, the near player seen from behind, so his right is the image's right.
Lengths are in torso lengths (shoulder midpoint to hip midpoint) so zoom drops out."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP, L_ANK, R_ANK = 5, 6, 9, 10, 11, 12, 15, 16
TYPES = ["serve", "forehand", "backhand", "forehand_slice", "backhand_slice", "unknown"]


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


def arrays(pose):
    """(frames, 17, 2) smoothed points (NaN where unseen) and the frames where the track switches id (a cut)."""
    pts = np.array([[p if p is not None else (np.nan, np.nan) for p in f] for f in pose["smooth"]], float)
    return pts, pose["id_switches"]


def speed(xy, fps, torso, cuts):
    """|d xy / dt| in torso lengths/s, central difference; NaN next to a cut or a gap."""
    v = np.full(len(xy), np.nan)
    v[1:-1] = np.linalg.norm(xy[2:] - xy[:-2], axis=1) * fps / 2 / torso[1:-1]
    for c in cuts:
        v[max(c - 1, 0):c + 1] = np.nan
    return v


def detect(pose, hand="right", params=None):
    p = params or StrokeParams()
    if not pose["smooth"]:
        return []
    fps, height = pose["fps"], pose["height"]
    pts, cuts = arrays(pose)
    if hand == "left":  # mirror: a left-hander's forehand is on the image's left
        pts[..., 0] = pose["width"] - pts[..., 0]
        pts = pts[:, [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
    racket, other = pts[:, R_WR], pts[:, L_WR]
    shoulders, hips = pts[:, [L_SH, R_SH]].mean(axis=1), pts[:, [L_HIP, R_HIP]].mean(axis=1)
    torso = np.linalg.norm(shoulders - hips, axis=1)
    torso = np.where(torso > 1, torso, np.nan)
    torso_ref = np.nanmedian(torso) if np.isfinite(torso).any() else 1.0
    torso = np.where(np.isnan(torso), torso_ref, torso)
    v = np.fmax(speed(racket, fps, torso, cuts), speed(other, fps, torso, cuts))  # two-handed backhands: the other

    peaks, _ = find_peaks(np.nan_to_num(v), height=p.min_speed, distance=max(1, round(p.min_gap_s * fps)))
    frame = lambda s: round(s * fps)
    out = []
    for c in peaks:
        a, b = max(c - frame(p.before_s), 0), min(c + frame(p.after_s), len(pts) - 1)
        win = slice(a, b + 1)
        seen = np.isfinite(racket[win, 1]).mean()
        t = torso[c]
        # serve: the racket wrist high at contact, and the other arm raised (the toss) earlier
        near = slice(max(c - frame(0.15), 0), c + frame(0.15) + 1)
        above = (shoulders[near, 1] - racket[near, 1]) / torso[near] > p.overhead
        toss_win = slice(max(c - frame(p.toss_max_s), 0), max(c - frame(0.3), 1))
        tossed = ((shoulders[toss_win, 1] - other[toss_win, 1]) / torso[toss_win] > p.toss).any()
        side = (racket[c, 0] - other[c, 0]) / t  # two-handed backhand: the wrists together; forehand: far apart
        sb, sa = max(c - frame(p.swing_s), 0), min(c + frame(p.swing_s), len(pts) - 1)
        drop = (racket[sa, 1] - racket[sb, 1]) / t  # > 0: the wrist goes down through contact (y is down)
        ankles = pts[c, [L_ANK, R_ANK], 1]
        if seen < p.min_seen or np.isnan(side):
            kind = "unknown"
        elif above.any() and tossed:
            kind = "serve"
        elif above.any():
            kind = "unknown"  # an overhead
        elif np.isfinite(ankles).all() and (ankles < p.near_net * height).all():
            kind = "unknown"  # near the net: a volley
        elif np.isnan(drop) or 0 < drop < p.slice_drop:
            kind = "unknown"  # a flat path: too close to call slice or topspin
        else:
            kind = ("forehand" if side > p.fh_spread else "backhand") + ("_slice" if drop >= p.slice_drop else "")
        start = serve_start(other, shoulders, c, fps, p) if kind == "serve" else split_step(hips, torso, c, fps, p)
        end = follow_through(v, c, fps, p)
        out.append({"type": kind, "start_s": round(int(start) / fps, 3), "contact_s": round(int(c) / fps, 3),
                    "end_s": round(int(end) / fps, 3), "score": round(float(v[c]), 2)})
    return out


def split_step(hips, torso, c, fps, p):
    """The last landing of a hop: a local low point of the hips (largest y) in the window before contact."""
    a, b = max(c - round(p.split_max_s * fps), 0), max(c - round(p.split_min_s * fps), 0)
    y = hips[a:b, 1] / torso[a:b]
    if len(y) < 3 or np.isnan(y).any():
        return max(c - round(p.start_fallback_s * fps), 0)
    lows, _ = find_peaks(y, prominence=p.split_dip)
    return a + int(lows[-1]) if len(lows) else max(c - round(p.start_fallback_s * fps), 0)


def serve_start(other, shoulders, c, fps, p):
    """The toss starts: the tossing wrist's lowest point before it rises above the shoulder."""
    a = max(c - round(p.toss_max_s * fps), 0)
    up = np.flatnonzero(other[a:c, 1] < shoulders[a:c, 1])
    if not len(up) or not np.isfinite(other[a:a + up[0] + 1, 1]).any():
        return max(c - round(p.start_fallback_s * fps), 0)
    y = other[a:a + up[0] + 1, 1][::-1]  # reversed: the last frame at the lowest point, when the rise begins
    return a + len(y) - 1 - int(np.nanargmax(y))


def follow_through(v, c, fps, p):
    """The first frame after contact where the racket wrist has slowed down."""
    a, b = c + 2, min(c + round(p.end_max_s * fps), len(v))
    slow = np.flatnonzero(v[a:b] < p.end_speed)
    return a + int(slow[0]) if len(slow) else min(c + round(p.end_fallback_s * fps), len(v) - 1)
