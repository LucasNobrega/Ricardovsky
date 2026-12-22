"""Find motion pulses by displacement in torso units, independent of playback FPS."""
from itertools import pairwise

import numpy as np


def pulses(xy, torso, cuts, minimum):
    """Relative speed peaks locate swings. Require a sustained excursion on either side."""
    valid = np.isfinite(xy).all(axis=1)
    edges = sorted({0, len(xy), *(c for c in cuts if 0 < c < len(xy)), *(np.flatnonzero(np.diff(valid)) + 1)})
    for start, end in pairwise(edges):
        if not valid[start] or end-start < 3:
            continue
        pts = xy[start:end]
        # Collapse duplicated source frames before estimating the local speed profile.
        steps = np.flatnonzero(np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6)
        if not len(steps):
            continue
        spacing = np.diff(steps)
        holds = np.flatnonzero(spacing > 2 * np.median(spacing)) + 1 if len(spacing) else []
        for group in np.split(steps, holds):
            frames = np.r_[group[0], group+1] + start
            yield from excursions(xy, torso, frames, minimum)


def excursions(xy, torso, frames, minimum):
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    path = xy[frames]
    speed = np.linalg.norm(np.diff(path, axis=0), axis=1)/torso[frames[1:]]
    envelope = gaussian_filter1d(np.pad(speed, 6), 1.6)
    peaks, _ = find_peaks(envelope, prominence=.001 * envelope.max())
    for k in peaks:
        left = right = k
        while left > 0 and envelope[left-1] > envelope[k]*.22:
            left -= 1
        while right+1 < len(envelope) and envelope[right+1] > envelope[k]*.22:
            right += 1
        a, b = max(0, left-6), min(len(path)-1, right-5)
        c = min(k-5, b)
        extent = np.linalg.norm(path[b]-path[a])/torso[frames[c]]
        if extent >= minimum and envelope[k] >= envelope[left:right+1].max():
            yield int(frames[a]), int(frames[c]), int(frames[b]), float(extent)


def measured_heads(pose, hand, objects):
    head = np.full((len(pose["smooth"]), 2), np.nan)
    for i, r in enumerate(((objects or {}).get("racket") or [])[:len(head)]):
        if not r or r.get("tracked") or r.get("inferred"):
            continue
        points = [r["kp"][j][:2] for j in (0, 1, 3, 4) if r["kp"][j] and r["kp"][j][2] >= .3]
        if len(points) >= 2:
            head[i] = np.mean(points, axis=0)
    if hand == "left":
        head[:, 0] = pose["width"] - head[:, 0]
    return head


def candidates(body, params):
    chosen = []
    for source, xy, minimum in [("wrist", body.racket - body.hips, params.wrist_travel),
                                ("racket", body.measured - body.hips, params.head_travel)]:
        proposals = pulses(xy, body.torso, body.cuts, minimum)
        for a, c, b, extent in sorted(proposals, key=lambda item: -item[3]):
            if not any(a <= peak <= b or start <= c <= end for start, peak, end, *_ in chosen):
                chosen.append((a, c, b, extent, source))
    return sorted(chosen)


def reversal(objects, body, hand, width):
    """A measured ball turn at a measured face can locate impact inside a swing."""
    ball = (objects or {}).get("ball") or []
    a, e = body.swing
    seen = []
    for i in range(a, min(e+1, len(ball))):
        if not ball[i] or ball[i][2] is None:
            continue
        if seen and np.array_equal(ball[i][:2], ball[seen[-1]][:2]):
            continue
        seen.append(i)
    if len(seen) < 5:
        return None
    max_span = 8 * np.median(np.diff(seen))
    matches = []
    for j in range(2, len(seen)-2):
        first, i, last = seen[j-2], seen[j], seen[j+2]
        if last-first > max_span or not np.isfinite(body.measured[i]).all():
            continue
        pre, point, post = np.array([ball[k][:2] for k in (first, i, last)], float)
        if hand == "left":
            point[0], pre[0], post[0] = width-point[0], width-pre[0], width-post[0]
        u, v = point-pre, post-point
        distance = np.linalg.norm(point-body.measured[i])/body.torso[i]
        # An incoming ball travelling towards the camera may barely move in the image.
        slow, fast = sorted(np.linalg.norm([u, v], axis=1) / body.torso[i])
        if distance < .45 and np.dot(u, v) < 0 and slow > .01 and fast > .04:
            matches.append((distance, i))
    return min(matches)[1] if matches else None
