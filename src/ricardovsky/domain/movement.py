"""The player on the court (TLD-0017): the feet in court metres per pose frame, through the court of each camera shot;
the far half (y > 0) is the far player's. numpy + OpenCV."""
import numpy as np

from ricardovsky.domain.geometry import Court

L_ANK, R_ANK = 15, 16  # COCO-17, the pose file's order


def feet(joints):
    """The point between the ankles seen (the one seen, when one is) in pixels, or None."""
    seen = [joints[i] for i in (L_ANK, R_ANK) if joints and joints[i]]
    return np.mean(seen, axis=0).tolist() if seen else None


def court_track(smooth, shots):
    """[[x, y] metres or None] per frame of smooth (the pose file's keypoints): the feet through their shot's court.
    shots: [(start_frame, end_frame, keypoints or None)], end exclusive.
    ponytail: the ankle (~8 cm up) is taken as on the ground, so points land ~0.2 m deep from a high camera; project at
    ankle height through the shot's Camera when a stat needs that."""
    out = [None] * len(smooth)
    for start, end, kp in shots:
        pts = {f: p for f in range(start, min(end, len(smooth))) if kp and (p := feet(smooth[f]))}
        for f, xy in zip(pts, Court(kp).metres(list(pts.values())) if pts else []):
            out[f] = xy
    return out


def near_only(strokes, track, fps):
    """(the strokes whose contact is not on the far half, how many were dropped): the far player's (#18). A contact
    without a court or feet is kept."""
    def far(s):
        f = round(s["contact_s"] * fps)
        return 0 <= f < len(track) and track[f] is not None and track[f][1] > 0

    kept = [s for s in strokes if not far(s)]
    return kept, len(strokes) - len(kept)
