"""Paired, isolated racket occlusions in source frame coordinates (#116)."""
import math
from collections import Counter, defaultdict
from itertools import pairwise
from statistics import median
from time import perf_counter

from ricardovsky.engines.racket.track import (
    ARM,
    BOTTOM,
    HANDLE,
    TOP,
    HeldRacketTracker,
    InterpRacketTracker,
    NoRacketTracker,
)
from ricardovsky.engines.racket.yolo import WristSelector

GAPS = (3, 5, 10, 15)


def boundaries(clip):
    n = len(clip["frames"])
    return sorted({0, n, *(f for f in clip["cuts"] + clip["id_switches"] if 0 < f < n)})


def windows(clip, lengths=GAPS):
    """Each half-open interval is a separate run, including the two edges of a shot."""
    for start, stop in pairwise(boundaries(clip)):
        for size in lengths:
            for a in range(start, stop - size + 1):
                yield a, a + size


def predict(clip, window=None, *, selector=None, trackers=None, timings=None, joint=False, rigid=False, body=False):
    """Each method starts from fresh selection, with no labels or prior fitted tracks."""
    start, end = window or (0, 0)
    joints = clip["smooth"]
    selector = selector or WristSelector()
    trackers = trackers or (NoRacketTracker(), InterpRacketTracker(), HeldRacketTracker())
    hand = clip["hand"]
    begin = perf_counter()
    near = [None if start <= f < end else selector.near(row, joints[f], hand)
            for f, row in enumerate(clip["dets"])]
    out = {"raw": [None if not r else {"box": r[0], "kp": r[1], "tracked": False} for r in near]}
    cuts = boundaries(clip)[1:-1]
    times = {} if timings is None else timings
    times["raw"] = 1000 * (perf_counter() - begin)
    for tracker in trackers:
        begin = perf_counter()
        out[tracker.name] = tracker.track(near, joints, hand, clip["fps"], cuts)
        times[tracker.name] = times["raw"] + 1000 * (perf_counter() - begin)
    if joint or rigid:
        from ricardovsky.engines.racket.joint import fit
        begin = perf_counter()
        out["joint"] = fit(clip, near, out["held"], boundaries(clip))
        times["joint"] = times["held"] + 1000 * (perf_counter() - begin)
        if rigid:
            begin = perf_counter()
            out["rigid"] = fit(clip, near, out["held"], boundaries(clip), rigid=True)
            times["rigid"] = times["held"] + 1000 * (perf_counter() - begin)
    if body:
        from ricardovsky.engines.racket.body import fit as fit_body
        begin = perf_counter()
        out["body"] = fit_body(clip, near, out["held"], boundaries(clip))[1]
        times["body"] = times["held"] + 1000 * (perf_counter() - begin)
    return out


def target(clip, frame, objects):
    """Choose once from labels and body geometry, independently of all predictions."""
    if len(objects) == 1:
        return 0
    joints = clip["smooth"][frame]
    wrist = joints and joints[ARM[clip["hand"]][1]]
    if not wrist:
        return None
    options = [(math.dist(wrist, obj["points"][HANDLE][:2]), i)
               for i, obj in enumerate(objects) if obj["points"][HANDLE]]
    return min(options)[1] if options else None


def shaft(top, base):
    x, y = top[0] - base[0], top[1] - base[1]
    return math.atan2(y, x) if x or y else None


class Score:
    """Pool counts and individual errors over frame occurrences in one or more trials."""

    def __init__(self):
        self.count = Counter()
        self.indices = {}
        self.errors = {"tip_px": [], "centre_px": [], "shaft_deg": []}

    def add(self, clip, labels, predicted, frames):
        for f in frames:
            if f not in labels:
                continue
            r = predicted[f]
            if not labels[f]:
                self.count["empty"] += 1
                self.count["false_positives"] += int(r is not None)
                continue
            i = target(clip, f, labels[f])
            if i is None:
                self.count["ambiguous"] += 1
                continue
            self.indices[f] = i
            self.measure(labels[f][i], r)

    def measure(self, obj, r):
        c = self.count
        c["targets"] += 1
        c["found"] += int(r is not None)
        x0, y0, x1, y1 = obj["box"]
        threshold = .1 * max(x1 - x0, y1 - y0)
        points = obj["points"]
        for k, point in enumerate(points):
            if not point or point[2] != 2:
                c["hidden" if point else "missing"] += 1
                continue
            c["visible"] += 1
            if r:
                p = r.get("handle_estimate", r["kp"][k]) if k == HANDLE else r["kp"][k]
                c["correct"] += int(p is not None and math.dist(point[:2], p[:2]) <= threshold)
        if r and r["kp"][TOP] and points[TOP] and points[TOP][2] == 2:
            self.head(points, r["kp"])

    def head(self, points, kp):
        def centre(pair):
            return [(pair[TOP][i] + pair[BOTTOM][i]) / 2 for i in (0, 1)]

        self.errors["tip_px"].append(math.dist(points[TOP][:2], kp[TOP][:2]))
        if not kp[BOTTOM] or not points[BOTTOM] or points[BOTTOM][2] != 2:
            return
        self.errors["centre_px"].append(math.dist(centre(points), centre(kp)))
        expected, actual = (shaft(p[TOP], p[BOTTOM]) for p in (points, kp))
        if expected is not None and actual is not None:
            self.errors["shaft_deg"].append(abs(math.degrees(math.remainder(actual - expected, math.tau))))

    def summary(self):
        c = self.count
        counts = {k: c[k] for k in ("targets", "found", "empty", "false_positives", "ambiguous",
                                    "visible", "hidden", "missing", "correct")}
        return {**counts, "coverage": c["found"] / c["targets"] if c["targets"] else None,
                "pck": c["correct"] / c["visible"] if c["visible"] else None,
                **{k: median(v) if v else None for k, v in self.errors.items()},
                "error_counts": {k: len(v) for k, v in self.errors.items()}}


def score(clip, labels, predicted, frames):
    result = Score()
    result.add(clip, labels, predicted, frames)
    return {**result.summary(), "target_indices": result.indices}


def gap_kind(clip, raw, start, end):
    edges = boundaries(clip)
    left, right = max(f for f in edges if f <= start), min(f for f in edges if f >= end)
    support = bool(any(raw[left:start])), bool(any(raw[end:right]))
    return {(True, True): "bracketed", (True, False): "trailing",
            (False, True): "leading", (False, False): "unsupported"}[support]


def run(clip, labels, *, lengths=GAPS, trial_id=None, selector=None, trackers=None, compare=False,
        contacts=(), identities=None):
    """Evaluate one recording. Baseline row counts frames, masked rows count frame occurrences."""
    if clip["hand"] not in ARM:
        raise ValueError("Set the dominant hand in Details or use --hand left or --hand right")
    from ricardovsky.engines.racket.comparison import Comparison
    comparison = Comparison(clip, labels, contacts, identities) if compare else None
    pooled = defaultdict(lambda: defaultdict(Score))
    runtime = defaultdict(Counter)
    trials = []

    def evaluate(window=None):
        times = {}
        output = predict(clip, window, selector=selector, trackers=trackers, timings=times, rigid=compare, body=compare)
        return output, times

    def collect(group, output, times, frames):
        if compare and "/" not in group:
            replay = group == "unmasked" if trial_id is None else group.isdigit()
            comparison.collect(group, output, frames, replay=replay)
        for name, track in output.items():
            pooled[group][name].add(clip, labels, track, frames)
            runtime[group][name] += times[name]

    baseline, elapsed = evaluate()
    collect("unmasked", baseline, elapsed, clip["frames"])
    natural = [f for f in labels if labels[f] and baseline["raw"][f] is None]
    collect("natural", baseline, elapsed, natural)
    for start, end in windows(clip, lengths):
        identifier = f"{start}-{end}"
        if trial_id is not None and trial_id != identifier:
            continue
        frames = range(start, end)
        if not any(f in labels for f in frames):
            continue
        output, elapsed = evaluate((start, end))
        kind = gap_kind(clip, output["raw"], start, end)
        collect(str(end - start), output, elapsed, frames)
        collect(f"{end - start}/{kind}", output, elapsed, frames)
        trials.append({"id": identifier, "start": start, "end": end, "kind": kind,
                       "metrics": {n: score(clip, labels, t, frames) for n, t in output.items()}})
    if trial_id is not None and not trials:
        raise ValueError(f"Unknown trial {trial_id}")
    summary = {group: {n: {**row.summary(), "runtime_ms": runtime[group][n]} for n, row in methods.items()}
               for group, methods in pooled.items()}
    return {"summary": summary, "trials": trials, "target_indices": pooled["unmasked"]["raw"].indices,
            **(comparison.report() if compare else {})}


def arm_trace(clip, selector):
    """Unmasked diagnostic only. No predicted rackets or annotations enter the arm state."""
    import numpy as np

    from ricardovsky.engines.racket.arm import ArmState, angular_motion

    n = len(clip["frames"])
    pose = np.full((n, 17, 2), np.nan)
    racket = np.full((n, 5, 2), np.nan)
    for f, joints in enumerate(clip["smooth"]):
        for j, point in enumerate(joints or []):
            if point:
                pose[f, j] = point[:2]
        selected = selector.near(clip["dets"][f], joints, clip["hand"])
        if selected:
            racket[f] = [point[:2] for point in selected[1]]
    state = ArmState.observe(pose, racket, clip["hand"])
    angles, speed, acceleration = angular_motion(state.angles, clip["seconds"], boundaries(clip))
    fields = {"shoulder_px": state.shoulder, "lengths_px": state.lengths,
              "shape": state.shape, "angles_rad": angles, "velocity_rad_s": speed, "acceleration_rad_s2": acceleration}
    butt = [point.tolist() if np.isfinite(point).all() else None for point in state.measured_butt]
    return {"butt_px": butt, "frames": clip["frames"], "seconds": clip["seconds"], "hand": clip["hand"],
            **{k: np.where(np.isfinite(v), v, None).tolist() for k, v in fields.items()}}
