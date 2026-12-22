"""Optional second pass. All corrections are bounded rotations around the fitted dominant wrist."""
import math
from copy import deepcopy
from itertools import pairwise

import numpy as np

from ricardovsky.engines.racket.benchmark import boundaries, predict, score
from ricardovsky.engines.racket.track import ARM, HANDLE, TOP, wrap


def angle(v):
    return math.atan2(v[1], v[0])


def support(clip, i, row):
    elbow, wrist = ARM["left" if clip["hand"] == "right" else "right"]
    joints = clip["raw"][i]
    if not joints or not all(joints[k] and joints[k][2] >= .6 for k in (elbow, wrist)):
        return None
    pivot = np.array(row["arm"][2])
    shaft = np.array(row["kp"][TOP][:2]) - pivot
    length = np.linalg.norm(shaft)
    grip = np.array(joints[wrist][:2]) - pivot
    if length < 5 or not .08 < np.dot(grip, shaft) / length**2 < .42:
        return None
    delta = wrap(angle(grip) - angle(shaft))
    if abs(delta) <= .48:
        return float(delta)


def rotate(row, delta):
    pivot = np.array(row["arm"][2])
    c, s = math.cos(delta), math.sin(delta)
    for k, p in enumerate(row["kp"]):
        if p is None or k == HANDLE:
            continue
        p[:2] = (pivot + np.array([[c, -s], [s, c]]) @ (p[:2] - pivot)).tolist()
    row["turn_correction_rad"] = row.get("turn_correction_rad", 0) + delta


def interval(clip, config, window):
    start, end = config.get("start", 0), config.get("end", len(clip["frames"])-1)
    for a, b in [(start, end+1), window or (start, end+1)]:
        if not 0 <= a < b <= len(clip["frames"]) or any(a < c < b for c in boundaries(clip)):
            raise ValueError("Invalid interval or crossed shot/player boundary")
    return range(start, end+1)


def nearest_swaps(clip, track, frames):
    """Nearest measured wrist to estimated butt, ignoring ties and breaks in visibility."""
    previous, changes, pairs = None, 0, 0
    for i in frames:
        row, joints = track[i], clip["raw"][i]
        butt = row and row["handle_estimate"]
        if not butt or not joints or not all(joints[j] and joints[j][2] >= .6 for j in (9, 10)):
            previous = None
            continue
        left, right = (math.dist(joints[j][:2], butt[:2]) for j in (9, 10))
        side = None if abs(left-right) < 1 else left < right
        if previous is not None and side is not None:
            pairs += 1
            changes += int(side != previous)
        previous = side
    return changes if pairs else None


def experiment(clip, labels, config, window=None, model=None):
    scope = interval(clip, config, window)
    result = predict(clip, window, joint=True)
    joint = result["joint"]
    refined = deepcopy(joint)
    prior = prior_turns(joint, config, model) if model else {}
    for i, turn in prior.items():
        rotate(refined[i], turn)
    supported = []
    if config.get("support") and config.get("stroke") == "backhand":
        cuts = set(boundaries(clip))
        turns = {i: d for i, row in enumerate(joint) if i in scope and row and (d := support(clip, i, row)) is not None}
        for i, delta in turns.items():
            if (i-1 in turns and i not in cuts) or (i+1 in turns and i+1 not in cuts):
                supported.append(i)
                if refined[i]["tracked"]:
                    rotate(refined[i], .35 * delta)
    contact = find_contact(clip, refined, config.get("audio", {}), scope) if config.get("contact") and clip.get("ball") else None
    if contact and refined[contact["frame"]]["tracked"]:
        rotate(refined[contact["frame"]], .3 * contact["angle"])
    frames = range(*window) if window else scope
    tracks = {"joint": joint, "refined": refined}
    scores = {name: score(clip, labels, track, frames) for name, track in tracks.items()}
    swaps = {name: nearest_swaps(clip, track, frames) for name, track in tracks.items()}
    return {**tracks, "swaps": swaps, "support": supported, "prior": prior, "contact": contact, "scores": scores,
            "pivot_changes": sum(a["kp"][HANDLE] != b["kp"][HANDLE] for a, b in zip(joint, refined) if a and b)}


def flight(clip, indices, i):
    samples = [j for j in indices if (b := clip["ball"][j]) and (b[2] or 0) >= .3][:3]
    if len(samples) < 2 or abs(samples[0]-i) > 2:
        return None
    time = np.array([clip["seconds"][j] - clip["seconds"][i] for j in samples])
    xy = np.array([clip["ball"][j][:2] for j in samples])
    velocity, intercept = np.polyfit(time, xy, 1)
    scatter = np.linalg.norm(xy - intercept - time[:, None]*velocity, axis=1).max()
    return velocity, intercept, scatter


def impact(clip, i, row, start, stop):
    points = row["kp"]
    if not all(points[k] for k in (0, 1, 3, 4)) or any(abs(i-b) <= 1 for b in clip.get("bounces", [])):
        return None
    incoming = flight(clip, range(i-1, max(start-1, i-5), -1), i)
    outgoing = flight(clip, range(i+1, min(stop, i+5)), i)
    if not incoming or not outgoing:
        return None
    v, a, scatter_a = incoming
    w, b, scatter_b = outgoing
    top, base, _, left, right = [np.array(p[:2]) if p else None for p in points]
    length = np.linalg.norm(top-base)
    width = np.linalg.norm(right-left)
    if min(length, width) < 2 or min(np.linalg.norm(v), np.linalg.norm(w)) < length * 2:
        return None
    # In image space a vertical reversal with little horizontal impulse is bounce-like.
    if v[1] > 0 > w[1] and abs(v[0]-w[0]) < .25 * (v[1]-w[1]):
        return None
    if abs(wrap(angle(v)-angle(w))) < .6:
        return None
    ball = (a+b)/2
    centre = (top+base)/2
    axis = (top-base)/length
    offset = ball-centre
    radius = math.hypot(2*np.dot(offset, axis)/length, 2*np.dot(offset, [-axis[1], axis[0]])/width)
    mismatch = (np.linalg.norm(a-b) + scatter_a + scatter_b)/length
    if radius > 1 or mismatch > .4:
        return None
    pivot = np.array(row["arm"][2])
    return {"frame": i, "window": [max(start, i-1), min(stop-1, i+1)], "ball_px": ball.tolist(),
            "cost": float(radius + mismatch), "angle": float(wrap(angle(ball-pivot)-angle(centre-pivot)))}


def find_contact(clip, track, audio, scope):
    edges = boundaries(clip)
    candidates = [event for start, stop in pairwise(edges) for i in range(start, stop)
                  if i in scope and track[i] and (event := impact(clip, i, track[i], start, stop))]
    if not candidates:
        return None
    event = min(candidates, key=lambda e: e["cost"])
    t = clip["seconds"][event["frame"]]
    limit = min(.025, .5 / clip["fps"])
    synced = 0 <= audio.get("sync_error_s", math.inf) <= limit / 2
    close = [p for p in audio.get("peaks_s", []) if abs(t-p) <= limit]
    use = synced and len(close) == 1
    return {**event, "audio": use, "time_s": close[0] if use else t}


PHASES = {"preparation", "backswing", "drop", "acceleration", "contact", "follow_through", "recovery"}


def relative(arm, tip):
    return wrap(angle(np.subtract(tip, arm[-1])) - angle(np.subtract(arm[-1], arm[-2])))


def reviewed_turn(clip, labels, i):
    from ricardovsky.engines.racket.benchmark import target

    objects = labels.get(i)
    elbow, wrist = ARM[clip["hand"]]
    joints = clip["smooth"][i]
    if not objects or not joints or not joints[elbow] or not joints[wrist]:
        return None
    k = target(clip, i, objects)
    tip = objects[k]["points"][TOP] if k is not None else None
    if tip and tip[2] == 2 and math.dist(tip[:2], joints[wrist]) > 1 and math.dist(joints[elbow], joints[wrist]) > 1:
        return relative([joints[elbow], joints[wrist]], tip[:2])
    return None


def learn(examples, roles):
    """A library of reviewed phase trajectories. Frame intervals include both endpoints."""
    model = []
    for name, stroke, clip, labels in examples:
        if roles.get(name) != "train":
            raise ValueError(f"{name} is not a training recording")
        start, end = stroke["start"], stroke["end"]
        if not 0 <= start < end < len(clip["frames"]) or any(start < c <= end for c in boundaries(clip)):
            raise ValueError("Stroke must stay inside one shot and player track")
        seconds = clip["seconds"]
        for phase, a, b in stroke["phases"]:
            if phase not in PHASES or not start <= a <= b <= end:
                raise ValueError("Invalid phase or frame interval")
            turns = {i: t for i in range(a, b+1) if (t := reviewed_turn(clip, labels, i)) is not None}
            if len(turns) < 2:
                continue
            times = np.array([seconds[i]-seconds[a] for i in turns])
            angles = np.unwrap(list(turns.values()))
            model.append({"stroke": stroke["stroke"], "phase": phase, "view": stroke["view"],
                          "start": (a-start)/(end-start), "end": (b-start)/(end-start),
                          "duration_s": seconds[b]-seconds[a], "times": times.tolist(),
                          "angle": angles.tolist(), "velocity": np.gradient(angles, times).tolist()})
    return model


def prior_turns(track, config, model):
    from scipy.interpolate import CubicHermiteSpline

    start, end = config["start"], config["end"]
    if not 0 <= start < end < len(track):
        raise ValueError("Invalid predicted stroke interval")
    turns = {i: relative(row["arm"], row["kp"][TOP][:2]) for i, row in enumerate(track)
             if row and start <= i <= end}
    votes = {}
    for example in model:
        if example["stroke"] != config["stroke"]:
            continue
        curve = CubicHermiteSpline(example["times"], example["angle"], example["velocity"], extrapolate=False)
        span = example["end"] - example["start"]
        proposals = {}
        for i, observed in turns.items():
            t = ((i-start)/(end-start) - example["start"]) / span * example["duration_s"]
            delta = wrap(curve(t) - observed)
            if np.isfinite(delta):
                proposals[i] = float(delta)
        checks = [abs(d) for i, d in proposals.items() if not track[i]["tracked"]]
        if len(checks) < 2 or max(checks) > .6:
            continue
        weight = .25 if example["view"] == config["view"] else .1
        for i, d in proposals.items():
            if track[i]["tracked"] and abs(d) < .7:
                votes.setdefault(i, []).append(weight*d)
    return {i: float(np.median(v)) for i, v in votes.items()}
