"""The player on the court (TLD-0017, TLD-0018): the ankles in court metres per pose frame, through the court of each
camera shot (the far half, y > 0, is the far player's), and how the near player moves, per video and per stroke.
No 3D: the feet are on the ground. numpy + OpenCV."""
import math

import cv2
import numpy as np

from ricardovsky.domain import court as model
from ricardovsky.domain.geometry import Court, follow

L_SH, R_SH, L_HIP, R_HIP, L_ANK, R_ANK = 5, 6, 11, 12, 15, 16  # COCO-17, the pose file's order
ANKLE_H = 0.08  # m: the ankle joint above the ground, where the pose puts the foot (#39)
SPEED_S = 0.2  # speed: displacement over this window, centred
MAX_SPEED = 7.0  # m/s: faster is the track jumping (pose errors, someone else), not a tennis player
STEP_S, STEP_SPEED, STEP_MIN = 0.1, 1.0, 0.2  # a step: an ankle faster than STEP_SPEED m/s that covers STEP_MIN m or more
SPLIT_MIN_S, SPLIT_MAX_S, SPLIT_DIP = 0.3, 1.5, 0.03  # split step: the hips' dip, torso lengths, in this window (v1's)
SPLIT_WIDTH_S = 0.04  # split-step width: the median over this either side of the landing (a frame or two)
STANCES = [(30, "open"), (60, "semi-open"), (105, "neutral"), (math.inf, "closed")]  # upper bound in degrees, band


def ankles(pose, shots):
    """((frames, 2, 2) the left and right ankle in court metres, NaN without a court or that ankle; (frames,) each
    frame's run of shots, -1 outside every shot: a camera move is one run, its court gliding, #23). pose: the pose
    file; shots: [(start, end, keypoints or None)], end exclusive. Each ankle is placed ANKLE_H up through its shot's camera, so it lands over the foot, not ~0.2 m behind
    it (#39); on the ground where the court gives no camera.
    ponytail: a foot in the air (a serve's jump) still reads deeper into the court; that needs the body in 3D."""
    smooth, size = pose["smooth"], (pose.get("width"), pose.get("height"))
    size = size if None not in size else None
    a, shot = np.full((len(smooth), 2, 2), np.nan), np.full(len(smooth), -1)
    for start, end, run, ka, kb, t in follow(shots):
        shot[start:end] = run
        seen = [(f, k) for f in range(start, min(end, len(smooth))) for k, j in enumerate((L_ANK, R_ANK))
                if ka and smooth[f] and smooth[f][j]]
        if seen:
            pts = [smooth[f][(L_ANK, R_ANK)[k]] for f, k in seen]
            pa = np.array(Court(ka).metres(pts, ANKLE_H, size))
            pb = pa if kb is ka else np.array(Court(kb).metres(pts, ANKLE_H, size))
            w = t[[f - start for f, _ in seen]][:, None]
            for (f, k), xy in zip(seen, pa + w * (pb - pa)):
                a[f, k] = xy
    return a, shot


def on_court(shots):
    """fn(frames, points) -> (n, 2) court metres of image points on the ground, NaN where the frame's shot has no
    court; through follow(shots), so gliding across a camera move (the pose step's stitcher maps every box's feet, #18)."""
    inv = [(s, e, *(np.linalg.inv(Court(k).homography()) for k in (ka, kb)), t) for s, e, _, ka, kb, t in follow(shots) if ka]

    def ground(frames, points):
        f, p = np.asarray(frames), np.asarray(points, float).reshape(-1, 2)
        out = np.full((len(f), 2), np.nan)
        for s, e, ha, hb, t in inv:
            i = (f >= s) & (f < e)
            if i.any():
                pa, pb = (cv2.perspectiveTransform(p[i][None], h)[0] for h in (ha, hb))
                out[i] = pa + t[f[i] - s][:, None] * (pb - pa)
        return out
    return ground


def midpoint(a):
    """(frames, 2): between the ankles, the one seen when one is; NaN without either."""
    with np.errstate(invalid="ignore"):
        return np.nansum(a, axis=1) / np.isfinite(a[..., 0]).sum(axis=1)[:, None]


def court_track(pose, shots):
    """[[x, y] metres or None] per frame: the feet."""
    return track_of(ankles(pose, shots)[0])


def track_of(a):
    """court_track from the ankles."""
    return [None if np.isnan(p[0]) else p.round(2).tolist() for p in midpoint(a)]


def near_only(strokes, track, fps):
    """(the strokes whose contact is not on the far half, how many were dropped): the far player's (#18). A contact
    without a court or feet is kept."""
    def far(s):
        f = round(s["contact_s"] * fps)
        return 0 <= f < len(track) and track[f] is not None and track[f][1] > 0

    kept = [s for s in strokes if not far(s)]
    return kept, len(strokes) - len(kept)


def the_players(strokes, people, person, fps):
    """(the strokes not made by the other person, how many were dropped) (TLD-0035): a contact inside a near-track
    segment of the other person is theirs. people: the pose file's near-track [[first, last, person]]."""
    def theirs(s):
        f = round(s["contact_s"] * fps)
        return any(a <= f <= b and p != person for a, b, p in people)

    kept = [s for s in strokes if not theirs(s)]
    return kept, len(strokes) - len(kept)


def speed(xy, shot, fps, window_s=SPEED_S):
    """m/s per frame: the displacement over window_s centred on it; NaN across shots, gaps, or over MAX_SPEED."""
    k, v = max(1, round(window_s * fps / 2)), np.full(len(xy), np.nan)
    if len(xy) > 2 * k:
        d = np.linalg.norm(xy[2 * k:] - xy[:-2 * k], axis=1) * fps / (2 * k)
        v[k:-k] = np.where((shot[2 * k:] == shot[:-2 * k]) & (d <= MAX_SPEED), d, np.nan)
    return v


def steps(a, shot, fps):
    """Foot moves of both ankles: runs faster than STEP_SPEED that cover STEP_MIN m or more.
    ponytail: the ankle alone (the pose has no heel or toe), so a count of foot moves, not a gait count."""
    n, k = 0, max(1, round(STEP_S * fps / 2))
    for xy in (a[:, 0], a[:, 1]):
        fast = np.r_[False, speed(xy, shot, fps, STEP_S) > STEP_SPEED, False]
        edges = np.flatnonzero(np.diff(fast.astype(int)))
        for s, e in zip(edges[::2], edges[1::2]):  # frames s..e-1 fast: the foot went from s-k to e-1+k
            n += bool(np.linalg.norm(xy[min(e - 1 + k, len(xy) - 1)] - xy[max(s - k, 0)]) >= STEP_MIN)
    return n


def video_stats(a, shot, fps):
    """{seconds tracked, distance_m, top_speed m/s (the 99th percentile: a few stray frames don't set it), steps,
    zones_s: seconds on the near half behind the baseline, between the baseline and the service line, inside it}."""
    mid = midpoint(a)
    v, y = speed(mid, shot, fps), mid[:, 1]
    zones = {"behind": y < -model.HALF_LENGTH, "middle": (y >= -model.HALF_LENGTH) & (y < -model.SERVICE),
             "inside": (y >= -model.SERVICE) & (y < 0)}
    return {"seconds": round(int(np.isfinite(y).sum()) / fps, 1), "distance_m": round(float(np.nansum(v)) / fps, 1),
            "top_speed": round(float(np.nanpercentile(v, 99)), 1) if np.isfinite(v).any() else None,
            "steps": steps(a, shot, fps), "zones_s": {z: round(int(m.sum()) / fps, 1) for z, m in zones.items()}}


def stance(left, right, forehand, hand):
    """(degrees, band): the line from the back foot to the front foot, facing the net (+y). 0 along the baseline
    (open), 90 towards the net (neutral), over 90 stepping across (closed). The back foot is the racket side's on a
    forehand, the other on a backhand.
    ponytail: fixed bands, no labels to fit them on yet."""
    racket, other = (left, right) if hand == "left" else (right, left)
    back, front = (racket, other) if forehand else (other, racket)
    open_x = -1 if forehand == (hand != "left") else 1  # where the front foot goes when standing open
    deg = round(math.degrees(math.atan2(front[1] - back[1], open_x * (front[0] - back[0]))))
    return deg, next(band for top, band in STANCES if deg < top)


def split_step(smooth, c, fps):
    """Seconds from the split step's landing to contact frame c; None without one."""
    f = landing(smooth, c, fps)
    return None if f is None else round((c - f) / fps, 2)


def landing(smooth, c, fps):
    """The split step's landing frame before contact frame c: the hips' lowest point (largest image y, torso
    lengths) SPLIT_MAX_S to SPLIT_MIN_S before c, SPLIT_DIP below both sides of the window; None without one."""
    lo, hi, y, torso = max(c - round(SPLIT_MAX_S * fps), 0), c - round(SPLIT_MIN_S * fps), [], []
    for j in smooth[lo:max(hi, lo)]:
        if not j or not all(j[i] for i in (L_SH, R_SH, L_HIP, R_HIP)):
            return None
        hip, sh = np.mean([j[L_HIP], j[R_HIP]], axis=0), np.mean([j[L_SH], j[R_SH]], axis=0)
        y.append(hip[1])
        torso.append(np.linalg.norm(hip - sh))
    if len(y) < 3:
        return None
    y = np.array(y) / max(float(np.median(torso)), 1.0)  # one torso for the window: the dip itself stretches it
    i = int(np.argmax(y))
    if 0 < i < len(y) - 1 and y[i] - max(y[:i].min(), y[i + 1:].min()) >= SPLIT_DIP:
        return lo + i
    return None


def split_width(a, smooth, f, fps):
    """(metres, hip widths): the feet apart at the split step's landing frame f, the median over SPLIT_WIDTH_S either
    side: in court metres where the court places both ankles, and as a share of the hip width in the picture, which
    needs no court (side views). Either None when unseen."""
    k = max(1, round(SPLIT_WIDTH_S * fps))
    near = range(max(f - k, 0), min(f + k + 1, len(smooth)))
    metres = [np.linalg.norm(a[g, 0] - a[g, 1]) for g in near if np.isfinite(a[g]).all()]
    hips = []
    for g in near:
        j = smooth[g]
        if j and all(j[i] for i in (L_HIP, R_HIP, L_ANK, R_ANK)):
            hip = np.linalg.norm(np.subtract(j[L_HIP], j[R_HIP]))
            if hip > 1:
                hips.append(np.linalg.norm(np.subtract(j[L_ANK], j[R_ANK])) / hip)
    return (round(float(np.median(metres)), 2) if metres else None, round(float(np.median(hips)), 1) if hips else None)


def stroke_stats(a, shot, smooth, fps, strokes, hand):
    """Per stroke {id, contact [x, y] m, stance, stance_deg, base_m (between the ankles), moved_m and top_speed from
    start to contact (to the end without one), split_s (none for a serve), split_width_m and split_width_hips (the feet
    apart at the split step's landing, in metres with a court and in hip widths)}, each None when unseen."""
    mid, last = midpoint(a), len(a) - 1
    v = speed(mid, shot, fps)

    def frame(t):
        return min(max(round(t * fps), 0), last)

    out = []
    for s in strokes:
        c = None if s["contact_s"] is None else frame(s["contact_s"])
        run = v[frame(s["start_s"]):(frame(s["end_s"]) if c is None else c) + 1]
        row = {"id": s["id"], "contact": None, "stance": None, "stance_deg": None, "base_m": None,
               "moved_m": round(float(np.nansum(run)) / fps, 1) if np.isfinite(run).any() else None,
               "top_speed": round(float(np.nanmax(run)), 1) if np.isfinite(run).any() else None,
               "split_s": None, "split_width_m": None, "split_width_hips": None}
        f = None if c is None or s["type"] == "serve" else landing(smooth, c, fps)
        if f is not None:
            row["split_s"] = round((c - f) / fps, 2)
            row["split_width_m"], row["split_width_hips"] = split_width(a, smooth, f, fps)
        if c is not None and np.isfinite(mid[c, 0]):
            row["contact"] = mid[c].round(2).tolist()
        if c is not None and np.isfinite(a[c]).all():
            row["base_m"] = round(float(np.linalg.norm(a[c, 0] - a[c, 1])), 2)
            if s["type"].startswith(("forehand", "backhand")):
                row["stance_deg"], row["stance"] = stance(a[c, 0], a[c, 1], s["type"].startswith("forehand"), hand)
        out.append(row)
    return out
