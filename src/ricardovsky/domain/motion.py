"""The motion model (TLD-0029): the near player as a chain of segments (pelvis, trunk, upper arm, forearm, racket) with
their angles over time and angular velocities, the phases of each stroke found from the racket's motion, and the
measures read from them. Kinematics on the picture (2D), never forces. numpy only: the API's env has no scipy.

Coordinates: x mirrored for a left-hander (so the racket side is always +x), y up. Angles in degrees, velocities in
degrees/s. Lengths in metres through the racket's head as the measuring stick (HEAD_M), or in racket lengths."""
from itertools import pairwise

import numpy as np

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12  # COCO-17, the pose file's order
TOP, BOTTOM = 0, 1  # the racket's head tip and head base: the detector's two surest points (TLD-0028)
RACKET_M, HEAD_M = 0.685, 0.33  # m: a racket's length, and its head's (tip to base) at ~100 sq in
KP_CONF = 0.3  # a racket keypoint below this confidence is unseen (the tracker's filled ones are 0.5)
SG_S = 0.1  # s: the Savitzky-Golay window for the angles and their derivatives (5 frames at 25 and 50 fps, 7 at 60); wider flattens the racket's peak
CHAIN = ("pelvis", "trunk", "elbow", "racket")  # proximal to distal
PEAK_BEFORE_S, PEAK_AFTER_S = 0.5, 0.1  # the chain's peaks are looked for this long before contact to this long after
PATH_S = 0.05  # the swing path: the head's direction over contact +- this
FINISH_FRAC = 0.2  # the follow-through ends when the head slows below this share of its peak speed
SCALE_S = 0.5  # the head's length is read over the stroke and this long around it


def runs(ok):
    """[(start, end)] of each run of True, end exclusive."""
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(ok, int), 0]))
    return list(zip(e[::2], e[1::2]))


def unwrap(deg):
    """Degrees unwrapped along each run of seen frames, so a turn past +-180 stays continuous."""
    out = deg.copy()
    for s, e in runs(np.isfinite(deg)):
        out[s:e] = np.degrees(np.unwrap(np.radians(deg[s:e])))
    return out


def window(fps):
    return max(5, round(SG_S * fps) // 2 * 2 + 1)


def savgol(y, fps, deriv=0):
    """Savitzky-Golay (quadratic) on each run of finite samples: the smoothed value, or its derivative per second.
    Edges are fitted on the run's first and last windows; a run shorter than the window stays NaN (a derivative of a
    few noisy points is noise)."""
    w = window(fps)
    h, out = w // 2, np.full(len(y), np.nan)
    pinv = np.linalg.pinv(np.vander(np.arange(-h, h + 1), 3, increasing=True))  # (3, w): the fit's coefficients

    def at(t):  # the weights giving the fit's value (or slope) at offset t from the window's centre
        return (np.array([1, t, t * t]) if deriv == 0 else np.array([0, 1, 2 * t])) @ pinv

    for s, e in runs(np.isfinite(y)):
        if e - s < w:
            continue
        seg = y[s:e]
        out[s + h:e - h] = np.convolve(seg, at(0)[::-1], "valid")
        for i in range(h):
            out[s + i], out[e - 1 - i] = at(i - h) @ seg[:w], at(h - i) @ seg[-w:]
    return out * (fps if deriv else 1)


def angle(v):
    return np.degrees(np.arctan2(v[:, 1], v[:, 0]))


def peak(v, lo, hi):
    """(frame, with sub-frame timing, value) of the largest |v| in [lo, hi): a parabola through the 3 samples around
    it, so a peak between two frames isn't read up to half a frame late. None when nothing is seen there."""
    a = np.abs(v[lo:hi])
    if not np.isfinite(a).any():
        return None
    i = int(np.nanargmax(a))
    f, y = float(lo + i), float(a[i])
    if 0 < i < len(a) - 1 and np.isfinite(a[i - 1:i + 2]).all():
        y0, y2 = a[i - 1], a[i + 1]
        d = y0 - 2 * y + y2
        if d < 0:
            off = 0.5 * (y0 - y2) / d
            f, y = f + off, y - 0.25 * (y0 - y2) * off  # the vertex
    return f, y


class Motion:
    """One video's chain: per frame the segments' angles and angular velocities; per stroke its phases and measures."""

    def __init__(self, smooth, racket, hand, fps):
        """smooth: the pose file's smooth keypoints per frame; racket: the objects file's racket per frame ({kp} or
        None), or None; hand: "right", "left" or None (right)."""
        n, m = len(smooth), -1.0 if hand == "left" else 1.0
        self.fps, self.n = fps, n
        p = np.full((n, 17, 2), np.nan)
        for f, j in enumerate(smooth):
            for k, pt in enumerate(j or []):
                if pt:
                    p[f, k] = pt[:2]
        r = np.full((n, 2, 2), np.nan)
        for f, x in enumerate((racket or [])[:n]):
            if x and not x.get("inferred"):
                kp = np.asarray(x["kp"], float)
                for k in (TOP, BOTTOM):
                    if kp[k, 2] >= KP_CONF:
                        r[f, k] = kp[k, :2]
        p *= (m, -1.0)
        r *= (m, -1.0)
        sh, el, wr, hip, o_sh, o_hip = ((R_SH, R_EL, R_WR, R_HIP, L_SH, L_HIP) if m > 0 else
                                        (L_SH, L_EL, L_WR, L_HIP, R_SH, R_HIP))  # the racket side, then the other
        self.hips_mid, self.shoulders_mid = (p[:, hip] + p[:, o_hip]) / 2, (p[:, sh] + p[:, o_sh]) / 2
        self.wrist, self.head = p[:, wr], (r[:, TOP] + r[:, BOTTOM]) / 2
        torso = np.linalg.norm(self.shoulders_mid - self.hips_mid, axis=1)
        a = {}
        for name, (x, y) in {"pelvis": (hip, o_hip), "trunk": (sh, o_sh)}.items():
            # turning about the vertical, seen from behind: the line's width shrinks (torso lengths: no zoom). Its
            # widest (95th percentile) is square to the camera; the rotation proxy is arccos(width / widest).
            # ponytail: 2D, its sign is lost; the body in 3D (phase 14) gives the real rotation
            w = np.linalg.norm(p[:, x] - p[:, y], axis=1) / torso
            ref = np.nanpercentile(w, 95) if np.isfinite(w).any() else np.nan
            a[name] = np.degrees(np.arccos(np.clip(w / ref, 0, 1)))
        a["separation"] = a["trunk"] - a["pelvis"]
        a["lean"] = np.degrees(np.arctan2(*(self.shoulders_mid - self.hips_mid).T))  # from the vertical, + to the racket side
        self.upper, self.forearm = unwrap(angle(p[:, el] - p[:, sh])), unwrap(angle(wr_el := p[:, wr] - p[:, el]))
        up = p[:, sh] - p[:, el]
        cos = np.sum(up * wr_el, axis=1) / (np.linalg.norm(up, axis=1) * np.linalg.norm(wr_el, axis=1))
        a["elbow"] = np.degrees(np.arccos(np.clip(cos, -1, 1)))  # 180 = straight
        a["racket"] = unwrap(angle(r[:, TOP] - r[:, BOTTOM]))
        a["lag"] = (a["racket"] - self.forearm + 180) % 360 - 180  # the racket against the forearm
        self.head_px = np.linalg.norm(r[:, TOP] - r[:, BOTTOM], axis=1)
        self.angles = {k: savgol(v, fps) for k, v in a.items()}
        self.velocity = {k: savgol(a[k], fps, 1) for k in CHAIN}
        self.head_v, self.wrist_v = (np.stack([savgol(x[:, i], fps, 1) for i in (0, 1)], 1) for x in (self.head, self.wrist))  # px/s

    def frame(self, t):
        return int(min(max(round(t * self.fps), 0), self.n - 1))

    def stroke(self, s):
        """Its phases (seconds), the chain's sequencing and the measures; None where unseen."""
        fps, lo, hi = self.fps, self.frame(s["start_s"]), self.frame(s["end_s"]) + 1
        k = round(SCALE_S * fps)
        head = self.head_px[max(lo - k, 0):hi + k]
        mpp = HEAD_M / np.nanpercentile(head, 95) if np.isfinite(head).any() else None  # m per pixel at the player
        speed = np.linalg.norm(self.head_v, axis=1) * (mpp or np.nan)  # m/s
        top = peak(speed, lo, hi)
        if s.get("contact_s") is not None:  # contact: the label's, else the head's peak speed, else the racket wrist's
            c = s["contact_s"] * fps
        else:
            c = (top or peak(np.linalg.norm(self.wrist_v, axis=1), lo, hi) or (None,))[0]
        out = {"id": s["id"], "contact_s": None, "phases": None, "head_speed": None, "head_speed_peak": None,
               "swing_path_deg": None, "drop": None, "lag_forward_deg": None, "lag_contact_deg": None,
               "contact_point": None, "finish": None, "sequence": None, "proximal_to_distal": None,
               "series": self.series(lo, hi)}
        if top:
            out["head_speed_peak"] = round(float(top[1]), 1)
        if c is None:
            return out
        cf = self.frame(c / fps)
        out["contact_s"] = round(float(c) / fps, 3)
        out["sequence"], out["proximal_to_distal"] = self.sequence(c, lo, hi)
        lags = self.angles["lag"]
        fwd = self.phases(lo, hi, cf, speed, top)
        if fwd:
            out["phases"] = {**{k: round(v / fps, 3) for k, v in fwd.items()}, "contact": out["contact_s"]}  # not frame-snapped
            out["lag_forward_deg"] = self.r(lags[fwd["forward"]], 0)
            drop = self.head[fwd["backswing"]:cf + 1, 1] - self.wrist[fwd["backswing"]:cf + 1, 1]
            if mpp and np.isfinite(drop).any():
                out["drop"] = round(max(0.0, -float(np.nanmin(drop))) * mpp / RACKET_M, 2)
        if mpp is None:
            return out
        out["head_speed"] = self.r(speed[cf], 1)
        out["lag_contact_deg"] = self.r(lags[cf], 0)
        d = round(PATH_S * fps)
        v = np.nanmean(self.head_v[max(cf - d, 0):cf + d + 1], axis=0) if np.isfinite(self.head_v[max(cf - d, 0):cf + d + 1]).any() else None
        if v is not None:
            out["swing_path_deg"] = round(float(np.degrees(np.arctan2(v[1], abs(v[0])))), 0)  # + low to high
        out["contact_point"] = self.where(self.head[cf] - self.hips_mid[cf], mpp)  # [to the racket side, up]
        if fwd:
            out["finish"] = self.where(self.head[fwd["finish"]] - self.shoulders_mid[fwd["finish"]], mpp)
        return out

    def sequence(self, c, lo, hi):
        """({segment: its peak angular speed's time from contact c (frames), s}, whether they come proximal to distal
        over the segments seen, at least 3: without the racket, pelvis, trunk, elbow)."""
        fps, cf = self.fps, self.frame(c / self.fps)
        seq = {}
        for name in CHAIN:
            pk = peak(self.velocity[name], max(cf - round(PEAK_BEFORE_S * fps), lo), min(cf + round(PEAK_AFTER_S * fps) + 1, hi))
            seq[name] = None if pk is None else round(float(pk[0] - c) / fps, 3)
        seen = [t for t in seq.values() if t is not None]
        return seq, all(a <= b for a, b in pairwise(seen)) if len(seen) >= 3 else None

    def phases(self, lo, hi, cf, speed, top):
        """{backswing, forward, contact, finish} frames from the racket's angular velocity: the forward swing turns the
        racket the way it turns at contact, the backswing before it the other way; the finish is where the head slows
        below FINISH_FRAC of its peak. None without the racket at contact."""
        w = self.velocity["racket"]
        if not np.isfinite(w[cf]) or w[cf] == 0:
            return None
        sign = np.sign(w[cf])
        f = cf
        while f > lo and np.sign(w[f - 1]) == sign:
            f -= 1
        b = f
        while b > lo and np.sign(w[b - 1]) == -sign:
            b -= 1
        e = cf
        while e < hi - 1 and not (speed[e] < FINISH_FRAC * top[1]):
            e += 1
        return {"backswing": b, "forward": f, "contact": cf, "finish": e}

    def series(self, lo, hi):
        """For the chain chart: seconds from the start, and each segment's angular velocity (deg/s, None unseen)."""
        return {"t": [round(i / self.fps, 3) for i in range(hi - lo)],
                **{k: [None if not np.isfinite(x) else round(float(x)) for x in self.velocity[k][lo:hi]] for k in CHAIN}}

    @staticmethod
    def r(x, nd):
        return None if not np.isfinite(x) else round(float(x), nd) if nd else round(float(x))

    @staticmethod
    def where(v, mpp):
        return None if not np.isfinite(v).all() else (v * mpp / RACKET_M).round(2).tolist()


def stroke_motion(pose, objects, hand, strokes):
    """Per stroke of the set its motion (Motion.stroke), for GET /api/stroke-sets/{id}/motion."""
    m = Motion(pose["smooth"], (objects or {}).get("racket"), hand, pose["fps"])
    return [m.stroke(s) for s in strokes]
