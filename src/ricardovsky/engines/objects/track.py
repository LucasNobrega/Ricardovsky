"""Ball track clean-up (TLD-0011): per-frame detections in, flights out. Between two events (a hit or a bounce) the
ball's image path is close to a quadratic in time, x(t) and y(t); a detection that fits no flight is dropped, a gap
inside a flight is filled from its fit, and nothing is joined across a cut or an event. numpy only."""
from dataclasses import dataclass
from itertools import pairwise

import numpy as np


@dataclass(frozen=True)
class TrackParams:
    max_speed: float = 2.5  # frame widths per second: a ball faster than this between two detections is another object
    max_gap_s: float = 0.2  # the longest gap inside a flight filled from its fit
    tol: float = 0.01  # frame widths: a detection this far from its flight's fit is not on it
    min_points: int = 4  # a chain or flight needs this many detections; fewer is noise
    reach: float = 3.5  # forearms (elbow to wrist) from a wrist: a ball this close is at the racket (it adds ~2.5)
    margin_m: float = 1.0  # a bounce lands on the court or this close to its lines
    static_s: float = 1.0  # a candidate in the same place (within tol) for most of this long is a fixed spot, not the ball


def fit(t, xy):
    """Quadratic x(t), y(t) through the points (least squares); a line or a point when there are too few."""
    deg = min(2, len(t) - 1)
    return [np.polyfit(t, xy[:, k], deg) for k in (0, 1)]


def at(coef, t):
    return np.stack([np.polyval(c, t) for c in coef], -1)


def pick(cands, fps, width, p):
    """One detection per frame from the detector's candidates {frame: [(x, y, conf), ...]}, biggest first: drop the
    fixed spots (a candidate with one within tol in 80 % of the frames static_s around it: a ball in play moves),
    then follow the candidate nearest the last pick if a ball could get there, else take the biggest."""
    n, tol = max(1, round(p.static_s * fps / 2)), p.tol * width
    pts = {f: np.array([c[:2] for c in cs], float) for f, cs in cands.items()}

    def fixed(f, xy):
        near = sum(1 for g in range(f - n, f + n + 1) if g != f and g in pts and
                   np.min(np.hypot(*(pts[g] - xy).T)) <= tol)
        return near >= 0.8 * 2 * n
    out, last = {}, None
    for f in sorted(cands):
        moving = [c for c in cands[f] if not fixed(f, np.array(c[:2]))]
        if not moving:
            continue
        if last is not None and 0 < f - last[0] <= p.max_gap_s * fps + 1:
            d = [np.hypot(c[0] - last[1][0], c[1] - last[1][1]) for c in moving]
            if min(d) <= p.max_speed * width * (f - last[0]) / fps:
                moving = [moving[int(np.argmin(d))]]
        out[f] = moving[0]
        last = (f, out[f][:2])
    return out


def chains(dets, cuts, fps, width, p):
    """Runs of detections close enough in time and space to be one ball: [[frame, ...], ...]. A detection too far
    from the run is skipped (an outlier) when one of the next ones continues the run, and starts a new run otherwise."""
    frames, cut = sorted(dets), set(cuts)
    max_gap = p.max_gap_s * fps + 1

    def joins(a, b):  # b can follow a: no cut between, within the gap, at a ball's speed
        return 0 < b - a <= max_gap and not any(c in cut for c in range(a + 1, b + 1)) and \
            np.hypot(*np.subtract(dets[b], dets[a])) <= p.max_speed * width * (b - a) / fps
    out = []
    for i, f in enumerate(frames):
        if out and joins(out[-1][-1], f):
            out[-1].append(f)
        elif out and any(joins(out[-1][-1], g) for g in frames[i + 1:i + 4]):
            continue  # off the run, and the run goes on after it
        else:
            out.append([f])
    return [c for c in out if len(c) >= p.min_points]


def flights(frames, dets, width, p):
    """A chain cut into flights: lists of frames, each fitting one quadratic; outliers are left out.
    A flight grows a point at a time; a point off the fit is an outlier when the points after it fit without it, and
    the start of the next flight (an event) when they don't. Consecutive flights share their boundary point."""
    tol = p.tol * width
    out, cur, i = [], [], 0
    xy = {f: np.asarray(dets[f], float) for f in frames}

    def fits(pts, f):
        c = fit(np.array(pts, float), np.array([xy[g] for g in pts]))
        return np.hypot(*(at(c, f) - xy[f])) <= tol
    while i < len(frames):
        f = frames[i]
        if len(cur) < 3 or fits(cur, f):
            cur.append(f)
            i += 1
            continue
        ahead = frames[i + 1:i + 3]
        if ahead and all(fits(cur, g) for g in ahead):  # this point alone is off: an outlier
            i += 1
            continue
        out.append(cur)  # the flight ends: the ball changed course here
        cur = [cur[-1]]
    out.append(cur)
    return [fl for fl in out if len(fl) >= p.min_points]


def in_reach(joints, point, reach):
    """The point is within racket reach of the player: a wrist closer than reach forearms (elbow to wrist).
    joints: one frame of the pose file's smooth keypoints (COCO order), None where unseen."""
    if not joints:
        return False
    for elbow, wrist in ((joints[7], joints[9]), (joints[8], joints[10])):
        if elbow and wrist and np.hypot(*np.subtract(point, wrist)) <= reach * np.hypot(*np.subtract(wrist, elbow)):
            return True
    return False


def to_court(point, keypoints, metres):
    """An image point on the ground -> court metres, through the homography of that frame's court (14 keypoints)."""
    import cv2
    h, _ = cv2.findHomography(np.asarray(keypoints, float), np.asarray(metres, float), 0)
    return cv2.perspectiveTransform(np.array([[point]], float), h)[0, 0].round(2).tolist()


def clean(dets, n_frames, fps, width, cuts=(), params=None, pose=None, ground=None, court=(5.485, 11.885)):
    """dets: {frame: (x, y)} from the detector. Returns (track, filled, events, dropped):
    track[f] = (x, y) or None for every frame; filled = frames taken from a fit, not seen; dropped = detections judged
    not to be the ball; events = [(frame, kind, metres | None)] where two flights meet, kind 'hit' or 'bounce':
    - within the near player's reach (pose: the pose file's smooth keypoints per frame): a hit;
    - else, where the shot has a court (ground(frame, xy) -> its point on the court plane in metres, or None): a bounce
      when that point is on the court (court: its half width and half length, plus margin_m). A hit is ~1 m up, so
      its point on the ground plane lands far behind the player;
    - else by the screen: a bounce turns the ball from going down the screen to going up (far court only)."""
    p = params or TrackParams()
    track, filled, events, kept = [None] * n_frames, [], [], set()
    for ch in chains(dets, cuts, fps, width, p):
        fls = flights(ch, dets, width, p)
        coefs = [fit(np.array(fl, float), np.array([dets[f] for f in fl], float)) for fl in fls]
        for fl, c in zip(fls, coefs):
            for f in fl:
                track[f] = tuple(map(float, dets[f]))
                kept.add(f)
            for a, b in pairwise(fl):
                if 1 < b - a <= p.max_gap_s * fps + 1:
                    for f in range(a + 1, b):
                        track[f] = tuple(map(float, at(c, f)))
                        filled.append(f)
        for (before, c0), (after, c1) in pairwise(zip(fls, coefs)):
            if before[-1] != after[0]:
                continue  # an outlier-free gap between flights is not an event we saw
            f, xy = after[0], dets[after[0]]
            m = ground(f, xy) if ground else None
            if pose and f < len(pose) and in_reach(pose[f], xy, p.reach):
                kind, m = "hit", None
            elif m is not None:
                on = abs(m[0]) <= court[0] + p.margin_m and abs(m[1]) <= court[1] + p.margin_m
                kind, m = ("bounce", m) if on else ("hit", None)
            else:
                vy0, vy1 = (np.polyval(np.polyder(c[1]), f) for c in (c0, c1))
                kind = "bounce" if vy0 > 0 > vy1 else "hit"
            events.append((f, kind, m))
    return track, sorted(filled), events, sorted(set(dets) - kept)
