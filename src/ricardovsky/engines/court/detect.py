"""Court geometry (TLD-0014): the court's keypoints in each camera shot of a video, by fitting a known court model
to the white lines (after Farin et al., "Robust camera calibration for sport videos using court models", 2004).
A video and the model (metres, lines) in; shots [{start, end, keypoints | None, score}] out. OpenCV + numpy, no weights.

The model comes in as arguments (the worker passes domain/court.py): engines import no other part of the project."""
import itertools
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CourtParams:
    work_width: int = 1280  # frames are fitted at this width (4K is no more accurate for lines, only slower)
    every_s: float = 0.5  # a keyframe this often (and the first frame after a cut): the court is followed from one to the next
    move: float = 0.01  # the court moved (a new shot) when its points moved this share of the frame width (median)
    cut: float = 0.5  # cut: Bhattacharyya distance between two consecutive frames' colour histograms above this
    bright: int = 150  # line pixel: at least this bright (0-255),
    contrast: int = 20  # and this much brighter than the pixels a line-width away on both sides
    max_lines: int = 8  # the longest image lines kept per direction
    min_score: float = 0.75  # a fit is a court when this share of its projected lines (in the frame) lies on line pixels
    # (0.6 let wrong courts through on a low handheld camera, scored 0.6-0.7; right ones score 0.85-0.95)
    min_length: float = 1.5  # and when the lines on line pixels add up to this many frame widths
    samples: int = 40  # points per model line when scoring


def white_mask(gray, p):
    """Thin bright lines: bright, and brighter than both neighbours tau px away across the line (rows or columns)."""
    tau = max(2, round(gray.shape[1] / 200))  # about two line widths at broadcast zoom
    g = gray.astype(np.int16)

    def ridge(axis):
        return (g - np.roll(g, tau, axis) > p.contrast) & (g - np.roll(g, -tau, axis) > p.contrast)
    return ((g > p.bright) & (ridge(0) | ridge(1))).astype(np.uint8) * 255


def image_lines(mask, p):
    """Hough segments merged into lines: (horizontals top to bottom, the others left to right), each as (a, b, c)
    with a x + b y + c = 0 and (a, b) a unit normal."""
    h, w = mask.shape
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=50, minLineLength=w // 20, maxLineGap=w // 100)
    clusters = []  # [line (a, b, c), angle, endpoints, length]
    for x1, y1, x2, y2 in [] if segs is None else segs.reshape(-1, 4).astype(float):  # (N, 1, 4) or (N, 4)
        angle, length = np.arctan2(y2 - y1, x2 - x1) % np.pi, np.hypot(x2 - x1, y2 - y1)
        mid = ((x1 + x2) / 2, (y1 + y2) / 2)
        for c in clusters:
            d_angle = abs(angle - c[1]) % np.pi
            if min(d_angle, np.pi - d_angle) < np.radians(2) and abs(c[0] @ (*mid, 1)) < w / 150:
                c[2] += [(x1, y1), (x2, y2)]
                c[3] += length
                break
        else:
            n = np.array([-(y2 - y1), x2 - x1]) / length
            clusters.append([np.array([*n, -n @ (x1, y1)]), angle, [(x1, y1), (x2, y2)], length])
    out = {True: [], False: []}
    for _, angle, pts, length in clusters:
        vx, vy, x0, y0 = cv2.fitLine(np.float32(pts), cv2.DIST_L2, 0, 0.01, 0.01).ravel()  # all endpoints of the line
        n = np.array([-vy, vx])
        horizontal = min(angle, np.pi - angle) < np.radians(25)
        out[horizontal].append((length, np.array([*n, -n @ (x0, y0)])))
    keep = {k: [line for _, line in sorted(v, key=lambda t: -t[0])[:p.max_lines]] for k, v in out.items()}
    return (sorted(keep[True], key=lambda ln: (-ln[2] - ln[0] * w / 2) / ln[1]),  # by y where it crosses the middle column
            sorted(keep[False], key=lambda ln: (-ln[2] - ln[1] * h / 2) / ln[0]))  # by x where it crosses the middle row


def homographies(src, dst):
    """Batched 4-point homographies: src, dst (N, 4, 2) -> (N, 3, 3), and which ones are well defined."""
    n = len(src)
    a = np.zeros((n, 8, 8))
    X, Y, x, y = src[..., 0], src[..., 1], dst[..., 0], dst[..., 1]
    a[:, 0::2, 0], a[:, 0::2, 1], a[:, 0::2, 2] = X, Y, 1
    a[:, 1::2, 3], a[:, 1::2, 4], a[:, 1::2, 5] = X, Y, 1
    a[:, 0::2, 6], a[:, 0::2, 7] = -x * X, -x * Y
    a[:, 1::2, 6], a[:, 1::2, 7] = -y * X, -y * Y
    b = dst.reshape(n, 8)
    ok = np.abs(np.linalg.det(a)) > 1e-9
    h = np.ones((n, 9))
    h[ok, :8] = np.linalg.solve(a[ok], b[ok][..., None])[..., 0]
    return h.reshape(n, 3, 3), ok


def refine(h, mask, metres, lines, near=4):
    """The 4-point fit made exact: each court line re-fitted to the line pixels within `near` px of where h puts it,
    each keypoint the crossing of its two refined lines, h re-fitted to all of them. h unchanged if too few are found."""
    pix = np.argwhere(mask > 0)[:, ::-1].astype(float)  # (x, y) of every line pixel
    found = {}  # ("h", y) or ("v", x) in metres -> the pixels of that image line
    for a, b in lines:
        p0, p1 = cv2.perspectiveTransform(np.array([[metres[a], metres[b]]], float), h)[0]
        d = p1 - p0
        along = (pix - p0) @ d / (d @ d)
        dist = np.abs((pix - p0) @ np.array([-d[1], d[0]])) / np.hypot(*d)
        key = ("h", metres[a][1]) if metres[a][1] == metres[b][1] else ("v", metres[a][0])
        found.setdefault(key, []).append(pix[(dist < near) & (along > 0.02) & (along < 0.98)])  # ends: other lines cross
    img = {}
    for key, chunks in found.items():
        pts = np.concatenate(chunks)
        if len(pts) >= 20:
            vx, vy, x0, y0 = cv2.fitLine(np.float32(pts), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            img[key] = np.array([-vy, vx, vy * x0 - vx * y0])
    src, dst = [], []
    for x, y in metres:
        if ("h", y) in img and ("v", x) in img:
            q = np.cross(img["h", y], img["v", x])
            if abs(q[2]) > 1e-9:
                src.append((x, y))
                dst.append(q[:2] / q[2])
    if len(src) < 6:
        return h
    better, _ = cv2.findHomography(np.array(src, float), np.array(dst, float), 0)
    return h if better is None else better


def plausible(hs, metres, wid, hgt):
    """Which homographies show a court as a camera behind the near baseline sees it: the doubles corners in front of
    the camera, a convex quadrilateral, the far baseline above and narrower than the near one, and big enough to read
    (a court squashed onto the net tape or one line also scores well on line pixels, so it is ruled out here)."""
    c = hs @ np.c_[metres[:4], np.ones(4)].T  # far left, far right, near left, near right
    if not len(c):
        return np.zeros(0, bool)
    front = (c[:, 2] > 0).all(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        fl, fr, nl, nr = (c[:, :2, i] / c[:, 2:, i] for i in range(4))
    quad = [fl, fr, nr, nl]
    def cross2(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    turns = [cross2(quad[(i + 1) % 4] - quad[i], quad[(i + 2) % 4] - quad[(i + 1) % 4]) for i in range(4)]
    convex = np.all([t > 0 for t in turns], 0)  # clockwise on screen (y down)
    area = 0.5 * np.abs(sum(cross2(quad[i], quad[(i + 1) % 4]) for i in range(4)))
    far_w, near_w = np.hypot(*(fr - fl).T), np.hypot(*(nr - nl).T)
    return (front & convex & (fl[:, 1] < nl[:, 1]) & (fr[:, 1] < nr[:, 1]) & (far_w < near_w)
            & (far_w > 0.1 * wid) & (area > 0.05 * wid * hgt))


def score(hs, on_line, metres, lines, p):
    """(on, off) per homography: image length of the projected court lines on line pixels, and off them, in the frame."""
    hgt, wid = on_line.shape
    t = (np.arange(p.samples) + 0.5) / p.samples
    pts = np.concatenate([np.outer(1 - t, metres[a]) + np.outer(t, metres[b]) for a, b in lines])  # (L*samples, 2)
    pts = np.c_[pts, np.ones(len(pts))].T
    on, off = np.zeros(len(hs)), np.zeros(len(hs))
    for c in range(0, len(hs), 4000):  # (4000, 3, P) floats at a time, not all ~47k hypotheses
        proj = hs[c:c + 4000] @ pts
        with np.errstate(divide="ignore", invalid="ignore"):
            px, py = proj[:, 0] / proj[:, 2], proj[:, 1] / proj[:, 2]
        # each sample stands for the image length to the next one on its line, at most an even share of the frame
        # width: a court shrunk onto one white blob then counts for little, a line running off-frame not for a lot
        step = np.hypot(np.gradient(px.reshape(len(px), -1, p.samples), axis=2),
                        np.gradient(py.reshape(len(py), -1, p.samples), axis=2)).reshape(px.shape)
        length = np.minimum(np.nan_to_num(step, nan=0.0), wid / p.samples)
        inside = (px >= 0) & (px < wid) & (py >= 0) & (py < hgt)
        hit = np.zeros_like(inside)
        hit[inside] = on_line[py[inside].astype(int), px[inside].astype(int)]
        on[c:c + 4000] = (length * hit).sum(1)
        off[c:c + 4000] = (length * (inside & ~hit)).sum(1)
    return on, off


def fit(gray, metres, lines, p, prev=None):
    """(H court metres -> image pixels, score) of the court in one frame; H is None when no court passes min_score.
    prev, the court a moment before in the same shot, is followed first: re-fitted to the line pixels near it, which
    is fast and keeps a moving camera's court consistent; the full search runs only when that fails."""
    hgt, wid = gray.shape
    mask = white_mask(gray, p)
    on_line = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0  # 1 px of slack each side

    def verdict(h, on, off):
        sc = float(on / (on + off)) if on else 0.0
        return (h if sc >= p.min_score and on >= p.min_length * wid else None), sc
    if prev is not None:
        h = refine(refine(prev, mask, metres, lines, near=wid / 100), mask, metres, lines)  # a 1 % move, then exact
        if plausible(h[None], metres, wid, hgt)[0]:
            h, sc = verdict(h, *(x[0] for x in score(h[None], on_line, metres, lines, p)))
            if h is not None:
                return h, sc
    horiz, vert = image_lines(mask, p)
    if len(horiz) < 2 or len(vert) < 2:
        return None, 0.0
    ys = sorted({y for _, y in metres}, reverse=True)  # model horizontals, far (top of the image) to near
    xs = sorted({x for x, _ in metres})  # model sidelines and centre line, left to right

    def cross(h, v):  # intersection of two lines; inf when parallel (dropped below)
        q = np.cross(h, v)
        with np.errstate(divide="ignore", invalid="ignore"):
            return q[:2] / q[2]
    src, dst = [], []
    for (i, j), (k, l) in itertools.product(itertools.combinations(range(len(horiz)), 2),
                                            itertools.combinations(range(len(vert)), 2)):
        quad = [cross(horiz[i], vert[k]), cross(horiz[i], vert[l]), cross(horiz[j], vert[k]), cross(horiz[j], vert[l])]
        if not np.all(np.isfinite(quad)) or np.any(np.abs(quad) > 4 * max(wid, hgt)):
            continue
        for (ya, yb), (xa, xb) in itertools.product(itertools.combinations(ys, 2), itertools.combinations(xs, 2)):
            src.append([(xa, ya), (xb, ya), (xa, yb), (xb, yb)])
            dst.append(quad)
    if not src:
        return None, 0.0
    hs, ok = homographies(np.array(src, float), np.array(dst, float))
    hs = hs[ok]
    hs = hs[plausible(hs, metres, wid, hgt)]
    if not len(hs):
        return None, 0.0
    on, off = score(hs, on_line, metres, lines, p)
    best = int(np.argmax(on - 0.5 * off))  # Farin: pixels of the model on lines, minus half those off them
    h, sc = verdict(hs[best], on[best], off[best])
    return (None if h is None else refine(h, mask, metres, lines)), sc


def run(video, metres, lines, params=None, progress=None):
    """The video cut into shots, each a stretch where the camera holds still, and the court of each:
    {fps, frames, width, height, shots: [{start, end, keypoints, score}]}. A cut, or the court moving more than
    `move` between two keyframes, starts a shot; a panning camera gives a shot per keyframe gap. Frames are counted as
    decoded, like the pose file; end is exclusive; keypoints in source pixels, or None where no court was found."""
    p = params or CourtParams()
    metres = np.array(metres, float)
    cap = cv2.VideoCapture(str(video))
    fps, total = cap.get(cv2.CAP_PROP_FPS), max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    every = max(1, round(p.every_s * fps))
    cuts, keys, prev, nxt, i, size, h = [0], [], None, 0, 0, None, None  # keys: (frame, keypoints | None, score)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            size = frame.shape[1], frame.shape[0]
            hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
            hist = cv2.normalize(cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]), None).ravel()
            if prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA) > p.cut:
                cuts.append(i)
                nxt, h = i, None  # a new shot: fit its first frame, from scratch
            if i >= nxt:
                k = p.work_width / size[0]  # source pixels -> work pixels
                gray = cv2.cvtColor(cv2.resize(frame, (p.work_width, round(size[1] * k))), cv2.COLOR_BGR2GRAY)
                h, sc = fit(gray, metres, lines, p, h)
                kp = None if h is None else cv2.perspectiveTransform(metres[None], h)[0] / k
                keys.append((i, kp, sc))
                nxt = i + every
            prev = hist
            i += 1
            if progress:
                progress(min(i / total, 0.99))
    finally:
        cap.release()
    tol = p.move * (size[0] if size else 1)

    def same(a, b):  # two keyframes show the same court (or both none)
        return (a is None) == (b is None) and (a is None or np.median(np.hypot(*(a - b).T)) < tol)
    shots = []
    for start, end in zip(cuts, [*cuts[1:], i]):
        inside = [kf for kf in keys if start <= kf[0] < end] or [(start, None, 0.0)]
        groups = [[inside[0]]]
        for kf in inside[1:]:
            if same(groups[-1][-1][1], kf[1]):
                groups[-1].append(kf)
            else:
                groups.append([kf])
        bounds = [start, *[(g[0][0] + prev_g[-1][0] + 1) // 2 for prev_g, g in itertools.pairwise(groups)], end]
        for g, b, e in zip(groups, bounds, bounds[1:]):  # a change lands halfway between the two keyframes
            _, kp, sc = max(g, key=lambda kf: kf[2])
            shots.append({"start": b, "end": e, "keypoints": None if kp is None else kp.round(1).tolist(), "score": round(sc, 3)})
    return {"fps": fps, "frames": i, "width": size[0] if size else 0, "height": size[1] if size else 0, "shots": shots}
