"""Offline full-body fit: pelvis, trunk, both arms, both legs and the racket solved together over each shot.

Source pixels, +y down, positive angles clockwise, NaN where unseen. The two shoulders are opposite ends of one line
through the top of the trunk, the two hips of one through the pelvis. Those lines are stored as components along and
across the trunk, so a player turning side-on passes through zero width without an undefined angle. Thighs and upper
arms turn relative to the trunk, each next link relative to the one before.
ponytail: image plane only and no ground contact, so a planted foot can slide. Needs the court camera (#124)."""
from itertools import pairwise

import numpy as np
from scipy.linalg import solveh_banded
from scipy.sparse import bsr_matrix, diags, eye, vstack

from ricardovsky.domain.motion import runs
from ricardovsky.engines.racket.arm import ArmState
from ricardovsky.engines.racket.joint import (
    CONF,
    estimate,
    interpolate,
    motion,
    physical,
    support,
)
from ricardovsky.engines.racket.track import ARM, TOP, wrap

FIRST = 5  # COCO joints 5 to 16: shoulders, elbows, wrists, hips, knees, ankles. The face is not modelled.
SHOULDERS, HIPS = (5, 6), (11, 12)
LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]  # each pair: a root link, then its child
PELVIS, SHOULDER, HIP = slice(0, 2), slice(2, 4), slice(4, 6)
LENGTH, ANGLE = 6, 16  # columns: trunk, the 8 limbs, wrist to racket tip
WIDTH = 26
# Typical change of velocity per 1/30 s: pixels, then radians. The arm and racket values are the joint fit's.
SCALE = np.array([6, 6, 5, 5, 5, 5, *[5] * 9, 14, .1, .18, .21, .18, .21, .18, .21, .18, .21, .24])
STRETCH = [0] * LENGTH + [.2] * 9 + [.05] + [0] * 10


def polar(link):
    length = np.linalg.norm(link, axis=1)
    return length, np.where(length >= 1, np.arctan2(link[:, 1], link[:, 0]), np.nan)


def frame(heading):
    c, s = np.cos(heading), np.sin(heading)
    return np.stack((c, s), axis=1), np.stack((-s, c), axis=1)


def observe(pose, racket, hand):
    """(n, WIDTH) parameters and the racket's (n, 5, 2) local shape from (n, 17, 2) joints and (n, 5, 2) racket points."""
    pose = pose.copy()
    for a, b in (SHOULDERS, HIPS):  # one side seen: its partner is taken at the same place
        for i, j in ((a, b), (b, a)):
            pose[:, i] = np.where(np.isfinite(pose[:, i]), pose[:, i], pose[:, j])
    for part, other, side in ((HIPS, SHOULDERS, 100), (SHOULDERS, HIPS, -100)):
        if np.isnan(pose[:, part]).all():  # out of the picture all along: any upright start, never reported
            pose[:, part] = pose[:, other] + [0, side]
    x = np.full((len(pose), WIDTH), np.nan)
    pelvis, chest = pose[:, HIPS].mean(axis=1), pose[:, SHOULDERS].mean(axis=1)
    x[:, PELVIS] = pelvis
    x[:, LENGTH], trunk = polar(chest - pelvis)
    x[:, ANGLE] = trunk
    along, across = frame(trunk)
    for part, (left, right) in ((SHOULDER, SHOULDERS), (HIP, HIPS)):
        half = (pose[:, right] - pose[:, left]) / 2
        x[:, part] = np.stack(((half * along).sum(1), (half * across).sum(1)), axis=1)
    parent = trunk
    for k, (a, b) in enumerate(LIMBS, 1):
        x[:, LENGTH + k], heading = polar(pose[:, b] - pose[:, a])
        x[:, ANGLE + k] = wrap(heading - (trunk if k % 2 else parent))
        parent = heading
    arm = ArmState.observe(pose, racket, hand)
    x[:, LENGTH + 9], x[:, ANGLE + 9] = arm.lengths[:, 2], arm.angles[:, 2]
    return x, arm.shape


def forward(x, shape, hand):
    """(n, 17, 2): the 12 joints from the left shoulder to the right ankle, then the racket's five points."""
    joints = {}
    trunk = x[:, ANGLE]
    along, across = frame(trunk)
    pelvis = x[:, PELVIS]
    chest = pelvis + x[:, LENGTH, None] * along
    for centre, part, (left, right) in ((chest, SHOULDER, SHOULDERS), (pelvis, HIP, HIPS)):
        half = x[:, part.start, None] * along + x[:, part.start + 1, None] * across
        joints[left], joints[right] = centre - half, centre + half
    headings = {}
    for k, (a, b) in enumerate(LIMBS, 1):
        headings[b] = x[:, ANGLE + k] + (trunk if k % 2 else headings[a])
        joints[b] = joints[a] + x[:, LENGTH + k, None] * frame(headings[b])[0]
    wrist = ARM[hand][1]
    u, v = frame(headings[wrist] + x[:, ANGLE + 9])
    size = x[:, LENGTH + 9, None]
    racket = [joints[wrist] + size * (shape[:, k, :1] * u + shape[:, k, 1:] * v) for k in range(5)]
    return np.stack([*(joints[j] for j in range(FIRST, 17)), *racket], axis=1)


def initial(x, times):
    """Every parameter on every frame: unwrapped, interpolated, and a neutral value where a part is never seen."""
    x = x.copy()
    lengths = x[:, LENGTH:ANGLE]
    lengths[lengths < 1] = np.nan
    for col in x[:, ANGLE:].T:
        good = np.isfinite(col)
        col[good] = np.unwrap(col[good])
    x = interpolate(x, times)
    neutral = np.zeros(WIDTH)
    torso = x[:, LENGTH]
    neutral[LENGTH:ANGLE] = np.median(torso) if np.isfinite(torso).all() else 100
    neutral[ANGLE] = -np.pi / 2
    return np.where(np.isfinite(x), x, neutral)


def solve(x, shape, data, times, hand):
    """Robust least squares over the shot. data: (n, 13, 3), the joints and the racket tip."""
    shape = np.nan_to_num(interpolate(shape, times))
    target, weight = np.nan_to_num(data[..., :2]), np.nan_to_num(data[..., 2:]) ** 2 / 2
    # The faint pull to the start only settles parts that nothing observes.
    rules = vstack((motion(times, SCALE, STRETCH), 1e-3 * eye(x.size)), format="csr")
    rest = np.r_[np.zeros(rules.shape[0] - x.size), 1e-3 * x.ravel()]
    count = data.shape[1]

    def residual(values):
        points = forward(values.reshape(x.shape), shape, hand)[:, :count]
        return np.r_[((points - target) * weight).ravel(), rules @ values - rest]

    def jacobian(values):
        # Complex step: exact derivatives of forward(), one column per parameter for all frames at once.
        p = values.reshape(x.shape).astype(complex)
        blocks = np.zeros((len(x), count, 2, WIDTH))
        for k in range(WIDTH):
            p[:, k] += 1e-20j
            blocks[..., k] = forward(p, shape, hand)[:, :count].imag / 1e-20
            p[:, k] = p[:, k].real
        blocks *= weight[..., None]
        body = bsr_matrix((blocks.reshape(len(x), -1, WIDTH), np.arange(len(x)), np.arange(len(x) + 1)))
        return vstack((body, rules), format="csr")

    lower = np.full_like(x, -np.inf)
    lower[:, LENGTH:ANGLE] = 1e-6
    fitted = minimise(residual, jacobian, x.ravel(), lower.ravel()).reshape(x.shape)
    return fitted, forward(fitted, shape, hand)


def minimise(residual, jacobian, x, lower, tolerance=1e-5, steps=200):
    """Levenberg-Marquardt on the soft L1 loss. A frame only meets the two after it, so the normal equations are a band
    2 x WIDTH wide, solved directly: 10 times faster than scipy's least_squares on a 120-frame shot."""
    def loss(r):
        return 2 * np.sum(np.sqrt(1 + r * r) - 1)

    r = residual(x)
    cost, damping = loss(r), 1e-3
    for _ in range(steps):
        weight = diags(1 / np.sqrt(1 + r * r))
        jac = jacobian(x)
        normal, gradient = (jac.T @ weight @ jac).todia(), jac.T @ (weight @ r)
        band = np.zeros((2 * WIDTH + 1, len(x)))
        for offset, row in zip(normal.offsets, normal.data):
            if offset <= 0:
                band[-offset, :row.size] = row[:len(x)]
        while damping < 1e12:
            damped = band.copy()
            damped[0] *= 1 + damping
            new = np.maximum(x - solveh_banded(damped, gradient, lower=True), lower)
            r_new = residual(new)
            after = loss(r_new)
            if after <= cost:
                break
            damping *= 4
        else:
            return x  # no step in any direction lowers the cost
        done = cost - after <= tolerance * cost
        x, r, cost, damping = new, r_new, after, max(damping / 5, 1e-9)
        if done:
            return x
    raise ValueError("Body fit did not converge")


def inputs(clip, start, stop, selected, held):
    """As the joint fit's: raw measurements are fitted, smoothed joints and held rackets only give the start."""
    n = stop - start
    pose, data, seed = np.full((n, 17, 2), np.nan), np.full((n, 17, 3), np.nan), np.full((n, 5, 2), np.nan)
    for i, f in enumerate(range(start, stop)):
        for j in range(FIRST, 17):
            raw, smooth = (clip[key][f] and clip[key][f][j] for key in ("raw", "smooth"))
            if raw:
                data[i, j - FIRST] = raw
            if smooth or raw:
                pose[i, j] = (smooth or raw)[:2]
        if selected[f]:
            data[i, 12:] = selected[f][1]
        if held[f]:
            seed[i] = physical(held[f])[:, :2]
    data[~(np.isfinite(data).all(axis=2) & (data[..., 2] >= CONF))] = np.nan
    seen = np.isfinite(data[:, 12:, 2])
    seed[seen] = data[:, 12:, :2][seen]
    return pose, data, seed


def joints(points, data, times, i, span):
    """One frame's 12 joints. A joint is unavailable before its first and after its last observation in the shot."""
    kp, source, errors, uncertainty = support(points, data, times, i)
    for k, (first, last) in enumerate(span):
        if not first <= i <= last:
            kp[k], source[k], errors[k], uncertainty[k] = None, "unavailable", None, None
    return {"kp": kp, "source": source, "correction_px": errors, "uncertainty_px": uncertainty}


def fit(clip, selected, held, edges):
    """(bodies, rackets), a row or None per frame. Bodies: joints 5 to 16 and the fitted angles in radians. Rackets: as
    the joint fit's, only between two supported directions in an unbroken run of the dominant wrist."""
    seconds = np.asarray(clip["seconds"], float)
    if seconds.shape != (len(selected),) or not np.isfinite(seconds).all() or (np.diff(seconds) <= 0).any():
        raise ValueError("Expected finite increasing sample times for the body fit")
    hand = clip["hand"]
    arm = [j - FIRST for j in (ARM[hand][0] - 2, *ARM[hand])]
    bodies, rackets = [None] * len(selected), [None] * len(selected)
    present = np.array([bool(row and any(row[j] for j in SHOULDERS + HIPS)) for row in clip["smooth"]])
    edges = sorted(set(edges).union(np.flatnonzero(np.diff(present)) + 1))
    for start, stop in pairwise(edges):
        if not present[start] or stop - start < 2:
            continue
        times = seconds[start:stop]
        pose, data, seed = inputs(clip, start, stop, selected, held)
        x, shape = observe(interpolate(pose, times), seed, hand)
        tip = 12 + TOP
        data[x[:, LENGTH + 9] < 1, tip] = np.nan
        anchored = np.isfinite(data[:, tip, 2]) & np.isfinite(x[:, ANGLE + 9])
        fitted, points = solve(initial(x, times), shape, data[:, :tip + 1], times, hand)
        spans = []
        for k in range(12):
            seen = np.flatnonzero(np.isfinite(data[:, k, 2]))
            spans.append((seen[0], seen[-1]) if len(seen) else (1, 0))
        for i in range(stop - start):
            bodies[start + i] = {**joints(points[i, :12], data[:, :12], times, i, spans), "angles": fitted[i, ANGLE:-1].tolist()}
        wrist = np.array([bool(clip["smooth"][f][arm[2] + FIRST]) for f in range(start, stop)])
        for a, b in runs(wrist):
            ids = a + np.flatnonzero(anchored[a:b])
            for i in range(ids[0], ids[-1] + 1) if len(ids) else ():
                row = estimate(points[i, arm], points[i, 12:], data[a:b, 12:], times[a:b], i - a)
                butt = data[i, 14, :2]
                rackets[start + i] = {**row, "measured_butt": butt.tolist() if np.isfinite(butt).all() else None}
    return bodies, rackets
