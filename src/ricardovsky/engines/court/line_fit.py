"""Court geometry (TLD-0014): the court's keypoints in each camera shot of a video, by fitting a known court model
to the white lines (after Farin et al., "Robust camera calibration for sport videos using court models", 2004).
A video and the model (metres, lines) in; shots [{start, end, keypoints | None, score}] out. OpenCV + numpy, no weights.

The model comes in as arguments (the worker passes domain/court.py). The stages, each a class with one job:
LineMask -> LineExtractor -> HypothesisGenerator -> CourtScorer -> CourtRefiner, per keyframe; ShotTracker cuts the
video into shots and follows the court from one keyframe to the next."""
import functools
import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from ricardovsky.engines.court.base import CourtDetector
from ricardovsky.registry import register


@functools.cache
def pool():
    """Threads for the scoring and the line fits: numpy and OpenCV release the GIL there."""
    return ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2)))


@dataclass(frozen=True)
class CourtParams:
    work_width: int = 1280  # frames are fitted at this width (4K is no more accurate for lines, only slower)
    every_s: float = 0.1  # a keyframe this often (and the first frame after a cut): the court is followed from one to the next
    move: float = 0.005  # the court moved (a new shot) when its points moved this share of the frame width (median) from the shot's first keyframe
    cut: float = 0.5  # cut: Bhattacharyya distance between two consecutive frames' colour histograms above this
    bright: int = 150  # line pixel: at least this bright (0-255),
    contrast: int = 20  # and this much brighter than the pixels a line-width away on both sides
    max_lines: int = 8  # the longest image lines kept per direction
    min_blob: float = 0.02  # lines are searched for first in line-pixel blobs this share of the frame width or longer:
    # a crowd, seats and text make many small blobs that join into long false lines and crowd out the court's (#28)
    min_score: float = 0.75  # a fit is a court when this share of its projected lines (in the frame) lies on line pixels
    # (0.6 let wrong courts through on a low handheld camera, scored 0.6-0.7; right ones score 0.85-0.95)
    min_length: float = 1.5  # and when the lines on line pixels add up to this many frame widths
    samples: int = 40  # points per model line when scoring


class LineMask:
    """Thin bright lines: bright, and brighter than both neighbours tau px away across the line (rows or columns)."""

    def __init__(self, p):
        self.p = p

    def __call__(self, gray):
        tau = max(2, round(gray.shape[1] / 200))  # about two line widths at broadcast zoom
        g = gray.astype(np.int16)

        def ridge(axis):
            return (g - np.roll(g, tau, axis) > self.p.contrast) & (g - np.roll(g, -tau, axis) > self.p.contrast)
        return ((g > self.p.bright) & (ridge(0) | ridge(1))).astype(np.uint8) * 255


class LineExtractor:
    """Group fitted lines by their angle to the strongest line, independent of camera roll."""

    def __init__(self, p):
        self.p = p

    def __call__(self, mask):
        w = mask.shape[1]
        segs = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=50, minLineLength=w // 20, maxLineGap=w // 100)
        if segs is None:
            return [], []
        clusters = self.clusters(segs.reshape(-1, 4).astype(float), w)
        first, second = [], []
        for _, _, pts, _ in sorted(clusters, key=lambda c: -c[3]):
            vx, vy, x0, y0 = cv2.fitLine(np.float32(pts), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            n = np.array([-vy, vx])
            group = first if not first or abs(n @ first[0][:2]) > np.cos(np.radians(25)) else second
            if len(group) < self.p.max_lines:
                group.append(np.array([*n, -n @ (x0, y0)]))
        return first, second

    @staticmethod
    def clusters(segs, w):
        """Segments of one line (within 2 degrees and w / 150 px of it): [line (a, b, c), angle, endpoints, length]."""
        clusters = []
        for x1, y1, x2, y2 in segs:  # (N, 1, 4) or (N, 4)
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
        return clusters


class HypothesisGenerator:
    """Match both assignments of the two image line families to the model axes."""

    def __init__(self, metres):
        self.metres = metres
        self.ys = sorted({y for _, y in metres}, reverse=True)  # model horizontals, far (top of the image) to near
        self.xs = sorted({x for x, _ in metres})  # model sidelines and centre line, left to right
        self.boxes = np.array([[(xa, ya), (xb, ya), (xa, yb), (xb, yb)] for (ya, yb), (xa, xb) in itertools.product(
            itertools.combinations(self.ys, 2), itertools.combinations(self.xs, 2))], float)  # each pair of both

    def __call__(self, horiz, vert, wid, hgt):
        """(N, 3, 3) homographies, court metres -> image pixels."""
        quads = self.quads(horiz, vert, wid, hgt)
        if not len(quads):
            return np.zeros((0, 3, 3))
        n = len(self.boxes)
        hs, ok = self.homographies(np.tile(self.boxes, (len(quads), 1, 1)), np.repeat(quads, n, axis=0))
        hs = hs[ok]
        hs = hs[self.plausible(hs, wid, hgt)]
        # The markings are symmetric under a half turn. Choose the lower end as
        # near, or the left end when the centre line runs across the screen.
        dx, dy = (hs[:, :2, 1] - hs[:, :2, 2] * hs[:, 2:, 1]).T
        flip = np.where(abs(dy) < 0.1 * abs(dx), dx < 0, dy > 0)
        hs[flip, :, :2] *= -1
        return hs

    @staticmethod
    def quads(horiz, vert, wid, hgt):
        """(N, 4, 2): the 4 crossings of each pair of horizontals with each pair of verticals, when finite and near the frame."""
        if len(horiz) < 2 or len(vert) < 2:
            return np.zeros((0, 4, 2))
        with np.errstate(divide="ignore", invalid="ignore"):  # parallel lines cross at infinity: dropped below
            q = np.cross(np.array(horiz)[:, None], np.array(vert)[None])
            q = q[..., :2] / q[..., 2:]
        (i, j), (k, l) = np.triu_indices(len(horiz), 1), np.triu_indices(len(vert), 1)
        quads = np.stack([q[i][:, k], q[i][:, l], q[j][:, k], q[j][:, l]], axis=2).reshape(-1, 4, 2)
        quads = quads[np.isfinite(quads).all((1, 2))]
        quads = quads[(np.abs(quads) <= 4 * max(wid, hgt)).all((1, 2))]
        # Order clockwise, then turn a quarter turn to exchange court axes.
        u, v = quads[:, 1] - quads[:, 0], quads[:, 2] - quads[:, 0]
        back = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] < 0
        quads[back] = quads[back][:, [1, 0, 3, 2]]
        return np.stack([quads, quads[:, [2, 0, 3, 1]]], axis=1).reshape(-1, 4, 2)

    @staticmethod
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

    def plausible(self, hs, wid, hgt):
        """Require a convex, readable court in front of the camera at any orientation."""
        c = hs @ np.c_[self.metres[:4], np.ones(4)].T  # far left, far right, near left, near right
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
        return front & convex & (np.minimum(far_w, near_w) > 0.1 * wid) & (area > 0.05 * wid * hgt)


class CourtScorer:
    """How much of each hypothesis' projected court lies on line pixels, and whether that makes it a court."""

    def __init__(self, p, metres, lines):
        self.p, self.metres, self.lines = p, metres, lines
        t = (np.arange(p.samples) + 0.5) / p.samples
        pts = np.concatenate([np.outer(1 - t, metres[a]) + np.outer(t, metres[b]) for a, b in lines])  # (L*samples, 2)
        self.pts = np.c_[pts, np.ones(len(pts))].T

    def __call__(self, hs, on_line):
        """(on, off) per homography: image length of the projected court lines on line pixels, and off them, in the frame."""
        # (1000, 3, P) floats at a time per thread, not all ~47k hypotheses
        parts = list(pool().map(lambda c: self.chunk(hs[c:c + 1000], on_line), range(0, len(hs), 1000)))
        return tuple(np.concatenate(p) for p in zip(*parts)) if parts else (np.zeros(0), np.zeros(0))

    def chunk(self, hs, on_line):
        hgt, wid = on_line.shape
        proj = hs @ self.pts
        with np.errstate(divide="ignore", invalid="ignore"):
            px, py = proj[:, 0] / proj[:, 2], proj[:, 1] / proj[:, 2]
        # each sample stands for the image length to the next one on its line, at most an even share of the frame
        # width: a court shrunk onto one white blob then counts for little, a line running off-frame not for a lot
        step = np.hypot(np.gradient(px.reshape(len(px), -1, self.p.samples), axis=2),
                        np.gradient(py.reshape(len(py), -1, self.p.samples), axis=2)).reshape(px.shape)
        length = np.minimum(np.nan_to_num(step, nan=0.0), wid / self.p.samples)
        inside = (px >= 0) & (px < wid) & (py >= 0) & (py < hgt)
        hit = np.zeros_like(inside)
        hit[inside] = on_line[py[inside].astype(int), px[inside].astype(int)]
        return (length * hit).sum(1), (length * (inside & ~hit)).sum(1)

    def verdict(self, h, on, off, wid):
        """(h, score), h None unless the score passes min_score and min_length."""
        sc = float(on / (on + off)) if on else 0.0
        return (h if sc >= self.p.min_score and on >= self.p.min_length * wid else None), sc


class CourtRefiner:
    """The 4-point fit made exact: each court line re-fitted to the line pixels within `near` px of where h puts it,
    each keypoint the crossing of its two refined lines, h re-fitted to all of them. h unchanged if too few are found."""

    def __init__(self, metres, lines):
        self.metres, self.lines = metres, lines

    def __call__(self, h, mask, near=4):
        img = self.image_lines(h, np.argwhere(mask > 0)[:, ::-1].astype(float), near)
        src, dst = [], []
        for x, y in self.metres:
            if ("h", y) in img and ("v", x) in img:
                q = np.cross(img["h", y], img["v", x])
                if abs(q[2]) > 1e-9:
                    src.append((x, y))
                    dst.append(q[:2] / q[2])
        if len(src) < 6:
            return h
        better, _ = cv2.findHomography(np.array(src, float), np.array(dst, float), 0)
        return h if better is None else better

    def image_lines(self, h, pix, near):
        """("h", y) or ("v", x) in metres -> its image line (a, b, c), fitted to the line pixels (x, y) near it."""
        def near_line(line):
            a, b = line
            p0, p1 = cv2.perspectiveTransform(np.array([[self.metres[a], self.metres[b]]], float), h)[0]
            d = p1 - p0
            along = (pix - p0) @ d / (d @ d)
            dist = np.abs((pix - p0) @ np.array([-d[1], d[0]])) / np.hypot(*d)
            key = ("h", self.metres[a][1]) if self.metres[a][1] == self.metres[b][1] else ("v", self.metres[a][0])
            return key, pix[(dist < near) & (along > 0.02) & (along < 0.98)]  # ends: other lines cross

        def fitted(chunks):
            pts = np.concatenate(chunks)
            if len(pts) < 20:
                return None
            vx, vy, x0, y0 = cv2.fitLine(np.float32(pts), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            return np.array([-vy, vx, vy * x0 - vx * y0])
        found = {}
        for key, pts in pool().map(near_line, self.lines):
            found.setdefault(key, []).append(pts)
        return {key: line for key, line in zip(found, pool().map(fitted, found.values())) if line is not None}


class ShotTracker:
    """The video cut into shots, each a stretch where the camera holds still: a cut, or the court moving more than
    `move` from the shot's first keyframe, starts a shot; a panning camera gives a shot each time it has moved that far."""

    def __init__(self, p, fit):
        self.p, self.fit = p, fit  # fit(gray, prev h) -> (h, score)

    def keyframes(self, cap, progress):
        """(cuts, keys [(frame, keypoints | None, score)], frames decoded, frame size) of the open video."""
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        every = max(1, round(self.p.every_s * cap.get(cv2.CAP_PROP_FPS)))
        cuts, keys, prev, nxt, i, size, h = [0], [], None, 0, 0, None, None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            size, hist = (frame.shape[1], frame.shape[0]), self.histogram(frame)
            if prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA) > self.p.cut:
                cuts.append(i)
                nxt, h = i, None  # a new shot: fit its first frame, from scratch
            if i >= nxt:
                h, kf = self.keyframe(frame, i, h)
                keys.append(kf)
                nxt = i + every
            prev, i = hist, i + 1
            if progress:
                progress(min(i / total, 0.99))
        return cuts, keys, i, size

    @staticmethod
    def histogram(frame):
        hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
        return cv2.normalize(cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]), None).ravel()

    def keyframe(self, frame, i, h):
        """(h, (frame, keypoints in source pixels | None, score)), fitted at work_width, following h."""
        k = self.p.work_width / frame.shape[1]  # source pixels -> work pixels
        gray = cv2.cvtColor(cv2.resize(frame, (self.p.work_width, round(frame.shape[0] * k))), cv2.COLOR_BGR2GRAY)
        h, sc = self.fit(gray, h)
        return h, (i, None if h is None else cv2.perspectiveTransform(self.fit.metres[None], h)[0] / k, sc)

    def shots(self, cuts, keys, frames, size):
        """[{start, end, keypoints, score}]: within each cut, keyframes grouped while they show the same court; a change
        lands halfway between the two keyframes; each shot takes its best-scored keyframe's court."""
        tol = self.p.move * (size[0] if size else 1)
        out = []
        for start, end in zip(cuts, [*cuts[1:], frames]):
            groups = self.groups([kf for kf in keys if start <= kf[0] < end] or [(start, None, 0.0)], tol)
            bounds = [start, *[(g[0][0] + prev_g[-1][0] + 1) // 2 for prev_g, g in itertools.pairwise(groups)], end]
            for g, b, e in zip(groups, bounds, bounds[1:]):
                _, kp, sc = max(g, key=lambda kf: kf[2])
                out.append({"start": b, "end": e, "keypoints": None if kp is None else kp.round(1).tolist(), "score": round(sc, 3)})
        return out

    @staticmethod
    def groups(inside, tol):
        # vs the group's first keyframe, not the previous one: a slow pan moves less than tol per keyframe, so
        # chaining would hold one frozen court through the whole pan (worse the shorter every_s)
        def same(a, b):  # two keyframes show the same court (or both none)
            return (a is None) == (b is None) and (a is None or np.median(np.hypot(*(a - b).T)) < tol)
        groups = [[inside[0]]]
        for kf in inside[1:]:
            if same(groups[-1][0][1], kf[1]):
                groups[-1].append(kf)
            else:
                groups.append([kf])
        return groups


class CourtFit:
    """The court in one frame, the stages put together for one court model."""

    def __init__(self, p, metres, lines):
        self.p, self.metres = p, metres
        self.mask, self.lines = LineMask(p), LineExtractor(p)
        self.hypotheses, self.scorer = HypothesisGenerator(metres), CourtScorer(p, metres, lines)
        self.refine = CourtRefiner(metres, lines)

    def __call__(self, gray, prev=None):
        """(H court metres -> image pixels, score); H is None when no court passes min_score. prev, the court a moment
        before in the same shot, is followed first: re-fitted to the line pixels near it, which is fast and keeps a
        moving camera's court consistent; the full search runs only when that fails."""
        hgt, wid = gray.shape
        mask = self.mask(gray)
        on_line = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0  # 1 px of slack each side
        if prev is not None:
            h = self.refine(self.refine(prev, mask, near=wid / 100), mask)  # a 1 % move, then exact
            if self.hypotheses.plausible(h[None], wid, hgt)[0]:
                h, sc = self.scorer.verdict(h, *(x[0] for x in self.scorer(h[None], on_line)), wid)
                if h is not None:
                    return h, sc
        return self.search(mask, on_line, wid, hgt)

    def search(self, mask, on_line, wid, hgt):
        """The full search: lines from the long blobs first (a crowd's small ones out), then, when that finds no court,
        from every line pixel (a line seen through the net mesh breaks into small blobs). Scoring and refining always
        read every line pixel."""
        h, sc = self.search_lines(self.long_blobs(mask), mask, on_line, wid, hgt)
        return (h, sc) if h is not None else self.search_lines(mask, mask, on_line, wid, hgt)

    def search_lines(self, lines_from, mask, on_line, wid, hgt):
        horiz, vert = self.lines(lines_from)
        if len(horiz) < 2 or len(vert) < 2:
            return None, 0.0
        hs = self.hypotheses(horiz, vert, wid, hgt)
        if not len(hs):
            return None, 0.0
        on, off = self.scorer(hs, on_line)
        best = int(np.argmax(on - 0.5 * off))  # Farin: pixels of the model on lines, minus half those off them
        h, sc = self.scorer.verdict(hs[best], on[best], off[best], wid)
        return (None if h is None else self.refine(h, mask)), sc


    def long_blobs(self, mask):
        """The mask without its blobs shorter than min_blob of the width (both sides of their box)."""
        _, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= self.p.min_blob * mask.shape[1]
        keep[0] = False  # the background
        return (keep[lab] * 255).astype(np.uint8)


@register("court.detector", "line_fit")
class LineFitCourtDetector(CourtDetector):
    """Today's Farin pipeline: keyframes every every_s, the previous court re-fitted to the line pixels near it, else
    the full search (white-line mask, Hough lines, every line pair matched to the model, scoring, plausibility)."""

    Params = CourtParams

    def fit(self, gray, metres, lines, prev=None):
        """The court in one frame: (H, score), as CourtFit."""
        return CourtFit(self.params, np.array(metres, float), lines)(gray, prev)

    def run(self, video, metres, lines, progress=None):
        tracker = ShotTracker(self.params, CourtFit(self.params, np.array(metres, float), lines))
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        try:
            cuts, keys, frames, size = tracker.keyframes(cap, progress)
        finally:
            cap.release()
        return {"fps": fps, "frames": frames, "width": size[0] if size else 0, "height": size[1] if size else 0,
                "shots": tracker.shots(cuts, keys, frames, size)}

    def sample(self, video, metres, lines, n):
        tracker = ShotTracker(self.params, CourtFit(self.params, np.array(metres, float), lines))
        cap, out, size = cv2.VideoCapture(str(video)), [], (0, 0)
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for i in np.linspace(total * 0.05, total * 0.95, n).astype(int):  # past an intro, before an outro
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, frame = cap.read()
                if ok:
                    size, (_, (_, kp, _)) = (frame.shape[1], frame.shape[0]), tracker.keyframe(frame, int(i), None)
                    out.append(None if kp is None else kp.tolist())
        finally:
            cap.release()
        return out, size
