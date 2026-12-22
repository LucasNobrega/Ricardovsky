"""Ball track clean-up (TLD-0011): per-frame detections in, flights out. Between two events (a hit or a bounce) the
ball's image path is close to a quadratic in time, x(t) and y(t); a detection that fits no flight is dropped, a gap
inside a flight is filled from its fit, and nothing is joined across a cut or an event. numpy only."""
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from ricardovsky.engines.ball.base import (
    CandidatePicker,
    EventClassifier,
    FlightTracker,
)
from ricardovsky.registry import register


@dataclass(frozen=True)
class TrackParams:
    max_speed: float = 2.5  # frame widths per second: a ball faster than this between two detections is another object
    max_gap_s: float = 0.2  # the longest gap inside a flight filled from its fit
    tol: float = 0.01  # frame widths: a detection this far from its flight's fit is not on it
    min_points: int = 4  # a chain or flight needs this many detections; fewer is noise
    reach: float = 3.5  # forearms (elbow to wrist) from a wrist: a ball this close is at the racket (it adds ~2.5)
    margin_m: float = 1.0  # a bounce lands on the court or this close to its lines
    static_s: float = 1.0  # a candidate in the same place (within tol) for most of this long is a fixed spot, not the ball
    still_m: float = 0.5  # metres: where the frame has a court, "the same place" is this close on the court
    static_share: float = 0.5  # a fixed spot: in the same place in this share of the frames static_s around it (a ball
    # lying still is part of the detector's background, so it is seen only now and then: 60-80 % of the frames on IW)
    play_gap_s: float = 2.5  # the ball unseen this long or less is still the same rally (#52)
    play_min_s: float = 0.5  # a rally needs the ball seen this long; less is a stray flight
    play_before_s: float = 1.5  # kept before a rally's first ball: the serve's routine, the split step
    play_after_s: float = 1.0  # kept after its last ball


class Quadratic:
    """x(t), y(t) through the points (least squares); a line or a point when there are too few."""

    def __init__(self, t, xy):
        deg = min(2, len(t) - 1)
        self.coef = [np.polyfit(t, xy[:, k], deg) for k in (0, 1)]

    def __call__(self, t):
        return np.stack([np.polyval(c, t) for c in self.coef], -1)

    def vy(self, t):
        """The speed down the screen at t."""
        return np.polyval(np.polyder(self.coef[1]), t)


@register("ball.picker", "nearest")
class NearestPicker(CandidatePicker):
    """Drop the fixed spots (a candidate with one in the same place in static_share of the frames static_s around it: a ball in
    play moves), then follow the candidate nearest the last pick if a ball could get there, else take the biggest.
    The same place is on the court where the frame has one: a camera pan moves a ball lying on the court, or a mark on
    it, across the picture, not across the court. Elsewhere it is in the picture."""

    Params = TrackParams

    def pick(self, cands, fps, width, ground=None, cuts=(), camera=None):
        p = self.params
        pts = self.places(cands, width, ground)
        out, last, ends = {}, None, (min(cands, default=0), max(cands, default=0))
        for f in sorted(cands):
            moving = [c for c, xy in zip(cands[f], pts[f]) if not self.fixed(pts, f, xy, fps, ends)]
            if not moving:
                continue
            if last is not None and 0 < f - last[0] <= p.max_gap_s * fps + 1:
                d = [np.hypot(c[0] - last[1][0], c[1] - last[1][1]) for c in moving]
                if min(d) <= p.max_speed * width * (f - last[0]) / fps:
                    moving = [moving[int(np.argmin(d))]]
            out[f] = moving[0]
            last = (f, out[f][:2])
        return out

    def places(self, cands, width, ground):
        """{frame: (n, 3)}: each candidate's place in units of "the same place": court metres / still_m where the frame
        has a court, else pixels / (tol * width); the third column keeps the two apart (a metre and a pixel never
        match)."""
        frames = [f for f, cs in cands.items() for _ in cs]
        xy = np.array([c[:2] for cs in cands.values() for c in cs], float).reshape(-1, 2)
        m = ground(frames, xy) if ground and frames else np.full_like(xy, np.nan)
        on = ~np.isnan(m[:, 0])
        flat = np.c_[np.where(on[:, None], m / self.params.still_m, xy / (self.params.tol * width)), on * 1e9]
        out, i = {}, 0
        for f, cs in cands.items():
            out[f], i = flat[i:i + len(cs)], i + len(cs)
        return out

    def fixed(self, pts, f, xy, fps, ends):
        """In the same place in static_share of the other frames static_s around f, the window clipped to ends (the first and
        last frame with candidates), so a spot is fixed at the start and end of the video too."""
        n = max(1, round(self.params.static_s * fps / 2))
        lo, hi = max(f - n, ends[0]), min(f + n, ends[1])
        near = sum(1 for g in range(lo, hi + 1)
                   if g != f and g in pts and len(pts[g]) and np.min(np.linalg.norm(pts[g] - xy, axis=1)) <= 1)
        return near >= self.params.static_share * max(1, hi - lo)


@register("ball.tracker", "quadratic")
class QuadraticFlightTracker(FlightTracker):
    """Detections chained at a ball's speed (never across a cut), each chain cut into flights where one quadratic in
    time stops fitting; a lone point off its flight is an outlier."""

    Params = TrackParams

    def flights(self, dets, cuts, fps, width):
        out = []
        for ch in self.chains(dets, cuts, fps, width):
            fls = self.split(ch, dets, width)
            out.append([(fl, Quadratic(np.array(fl, float), np.array([dets[f] for f in fl], float))) for fl in fls])
        return out

    def chains(self, dets, cuts, fps, width):
        """Runs of detections close enough in time and space to be one ball: [[frame, ...], ...]. A detection too far
        from the run is skipped (an outlier) when one of the next ones continues the run, and starts a new run otherwise."""
        p, frames, cut = self.params, sorted(dets), set(cuts)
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

    def split(self, frames, dets, width):
        """A chain cut into flights: lists of frames, each fitting one quadratic; outliers are left out.
        A flight grows a point at a time; a point off the fit is an outlier when the points after it fit without it,
        and the start of the next flight (an event) when they don't. Consecutive flights share their boundary point."""
        tol = self.params.tol * width
        out, cur, i = [], [], 0
        xy = {f: np.asarray(dets[f], float) for f in frames}

        def fits(pts, f):
            times = np.array(pts, float) - f
            points = np.array([xy[g] for g in pts])
            if np.linalg.norm(Quadratic(times, points)(0) - xy[f]) <= tol:
                return True
            # Three noisy samples determine a quadratic exactly. Allow a straight
            # flight too until there is a fourth sample to constrain curvature.
            return len(pts) == 3 and np.linalg.norm(np.polyfit(times, points, 1)[1] - xy[f]) <= tol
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
        return [fl for fl in out if len(fl) >= self.params.min_points]


@register("ball.tracker", "ballistic")
class BallisticFlightTracker(QuadraticFlightTracker):
    """Local constant-acceleration bridges anchored to the observed ends of an occlusion."""

    def bridge(self, fit, frames, index, dets, fps, width):
        a, b = frames[index:index + 2]
        neighbors = frames[max(0, index - 4):index + 6]
        # Least-squares curvature around a straight chord. The correction vanishes at both ends.
        left, right = np.array(dets[a]), np.array(dets[b])

        def chord(t):
            return left + t[:, None] * (right - left)

        u = (np.array(neighbors) - a) / (b - a)
        basis = u * (u - 1)
        residual = np.array([dets[f] for f in neighbors]) - chord(u)
        if not np.any(basis):
            return []
        curvature = basis @ residual / (basis @ basis)
        t = np.linspace(0., 1., b - a + 1)
        path = chord(t) + (t * (t - 1))[:, None] * curvature
        # Reject implausible acceleration through a turn or a jump, even inside a surviving chain.
        if np.linalg.norm(np.diff(path, axis=0), axis=1).max() > self.params.max_speed * width / fps:
            return []
        error = np.linalg.norm(path - fit(np.arange(a, b + 1)), axis=1)
        return path[1:-1] if error.max() <= self.params.tol * width else []


@register("ball.events", "court")
class CourtEventClassifier(EventClassifier):
    """- within the near player's reach (pose: the pose file's smooth keypoints per frame): a hit;
    - else, where the shot has a court (ground(frame, xy) -> its point on the court plane in metres, or None): a bounce
      when that point is on the court (court: its half width and half length, plus margin_m). A hit is ~1 m up, so its
      point on the ground plane lands far behind the player;
    - else by the screen: a bounce turns the ball from going down the screen to going up (far court only)."""

    Params = TrackParams

    def classify(self, f, xy, before, after, pose=None, ground=None, court=(5.485, 11.885)):
        m = ground(f, xy) if ground else None
        if pose and f < len(pose) and self.in_reach(pose[f], xy, self.params.reach):
            return "hit", None
        if m is not None:
            on = abs(m[0]) <= court[0] + self.params.margin_m and abs(m[1]) <= court[1] + self.params.margin_m
            return ("bounce", m) if on else ("hit", None)
        return ("bounce" if before.vy(f) > 0 > after.vy(f) else "hit"), m

    @staticmethod
    def in_reach(joints, point, reach):
        """The point is within racket reach of the player: a wrist closer than reach forearms (elbow to wrist).
        joints: one frame of the pose file's smooth keypoints (COCO order), None where unseen."""
        if not joints:
            return False
        for elbow, wrist in ((joints[7], joints[9]), (joints[8], joints[10])):
            if elbow and wrist and np.hypot(*np.subtract(point, wrist)) <= reach * np.hypot(*np.subtract(wrist, elbow)):
                return True
        return False


class BallTrack:
    """The ball's track from the picked detections: the flights of the tracker, their gaps filled, their meeting points
    classified."""

    def __init__(self, tracker, events):
        self.tracker, self.events = tracker, events
        self.params = tracker.params

    def clean(self, dets, n_frames, fps, width, cuts=(), pose=None, ground=None, court=(5.485, 11.885)):
        """dets: {frame: (x, y)}. Returns (track, filled, events, dropped): track[f] = (x, y) or None for every frame;
        filled = frames taken from a fit, not seen; dropped = detections judged not to be the ball;
        events = [(frame, kind, metres | None)] where two flights meet, kind 'hit' or 'bounce'."""
        track, filled, events, kept = [None] * n_frames, [], [], set()
        for run in self.tracker.flights(dets, cuts, fps, width):
            for fl, q in run:
                kept.update(fl)
                filled += self.fill(track, fl, q, dets, fps, width)
            for (before, q0), (after, q1) in pairwise(run):
                if before[-1] == after[0]:  # an outlier-free gap between flights is not an event we saw
                    f, xy = after[0], dets[after[0]]
                    events.append((f, *self.events.classify(f, xy, q0, q1, pose, ground, court)))
        return track, sorted(filled), events, sorted(set(dets) - kept)

    def play(self, track, fps):
        """The rallies (#52): [[start_s, end_s]] where the ball is in play, padded by play_before_s and play_after_s;
        the rest is dead time. track: the ball per frame, None where it isn't (clean()'s track).
        ponytail: from the ball alone; a rally the ball track misses is dead time, players' movement could back it."""
        p, runs, out = self.params, [], []
        for f in (f for f, xy in enumerate(track) if xy is not None):
            if runs and f - runs[-1][1] <= p.play_gap_s * fps:
                runs[-1][1:] = [f, runs[-1][2] + 1]
            else:
                runs.append([f, f, 1])
        for a, b, n in runs:
            if n < p.play_min_s * fps:
                continue
            start, end = max(0.0, a / fps - p.play_before_s), min(len(track) / fps, (b + 1) / fps + p.play_after_s)
            if out and start <= out[-1][1]:
                out[-1][1] = round(end, 2)
            else:
                out.append([round(start, 2), round(end, 2)])
        return out

    def fill(self, track, fl, q, dets, fps, width):
        """The flight's detections into track, and its gaps up to max_gap_s from its fit; the frames filled."""
        filled = []
        for f in fl:
            track[f] = tuple(map(float, dets[f]))
        for i, (a, b) in enumerate(pairwise(fl)):
            if 1 < b - a <= self.params.max_gap_s * fps + 1:
                for f, point in enumerate(self.tracker.bridge(q, fl, i, dets, fps, width), a + 1):
                    track[f] = tuple(map(float, point))
                    filled.append(f)
        return filled
