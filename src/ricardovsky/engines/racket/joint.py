"""Offline joint fit. Only the masked selector output and the corresponding held fit enter here."""
from itertools import pairwise

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import bsr_matrix, diags, kron, vstack

from ricardovsky.engines.racket.arm import ArmState
from ricardovsky.engines.racket.track import ARM, BOTTOM, HANDLE, LEFT, RIGHT, TOP

CONF = .3


def interpolate(values, times):
    """Independent finite columns, using video time. No evidence stays missing."""
    result = values.copy()
    for column in result.reshape(len(times), -1).T:
        good = np.isfinite(column)
        if good.any():
            column[:] = np.interp(times, times[good], column[good])
    return result


def physical(row):
    points = np.array(row["kp"], float)
    if "handle_estimate" in row:
        points[HANDLE] = row["handle_estimate"]
    return points


def inputs(clip, start, stop, selected, held):
    """Raw data is fitted once. Smoothed joints and held estimates only seed the optimisation."""
    n = stop - start
    e, w = ARM[clip["hand"]]
    pose = np.full((n, 17, 2), np.nan)
    data = np.full((n, 8, 3), np.nan)
    seed = np.full((n, 5, 2), np.nan)
    for i, f in enumerate(range(start, stop)):
        for k, j in enumerate((e - 2, e, w)):
            raw, smooth = clip["raw"][f], clip["smooth"][f]
            if raw and raw[j]:
                data[i, k] = raw[j]
            if smooth and smooth[j]:
                pose[i, j] = smooth[j][:2]
            else:
                pose[i, j] = data[i, k, :2]
        if selected[f]:
            data[i, 3:] = selected[f][1]
        if held[f]:
            seed[i] = physical(held[f])[:, :2]
    visible = np.isfinite(data).all(axis=2) & (data[:, :, 2] >= CONF)
    data[~visible] = np.nan
    seed[visible[:, 3:]] = data[:, 3:, :2][visible[:, 3:]]
    return pose, data, seed


def motion(times, scale, stretch=(0, 0, .2, .2, .05, 0, 0, 0)):
    """Linear residuals on projected lengths (stretch: a weight per column) and changes of velocity, scaled to 30 fps."""
    n = len(times)
    dt = np.diff(times) * 30
    diff = diags((-1 / dt, 1 / dt), (0, 1), shape=(n - 1, n))
    length = kron(diff, diags(stretch))
    if n < 3:
        return length.tocsr()
    second = diags((-np.ones(n-2), np.ones(n-2)), (0, 1), shape=(n-2, n-1)) @ diff
    return vstack((length, kron(second, diags(1 / scale))), format="csr")


def template(state, data, times):
    """Robust shot-wide axial proportions. Side labels may flip as the face rolls."""
    local = state.shape
    measured = np.isfinite(data[:, 3:, 2])
    reliable = measured[:, TOP] & measured[:, BOTTOM] & np.isfinite(local[:, BOTTOM, 0])
    ratios = local[reliable, BOTTOM, 0]
    ratios = ratios[(ratios > .1) & (ratios < .95)]
    base = np.median(ratios) if ratios.size else .5
    butt = local[reliable & measured[:, HANDLE], HANDLE, 0]
    offset = np.median(butt) if butt.size else 0.
    both = measured[:, LEFT] & measured[:, RIGHT]
    cross = local[:, LEFT, 1] - local[:, RIGHT, 1]
    order = cross[both & reliable & (abs(cross) > .02)]
    sign = np.sign(np.median(order)) if order.size else -1
    swap = both & (cross * sign < 0)
    data[swap, 3 + LEFT:3 + RIGHT + 1] = data[swap, 3 + LEFT:3 + RIGHT + 1][:, ::-1]
    width = np.linalg.norm(data[:, 3 + LEFT, :2] - data[:, 3 + RIGHT, :2], axis=1) / 2
    width = interpolate(width, times)
    mid = (1 + base) / 2
    shape = np.tile([[1, 0], [base, 0], [offset, 0], [mid, 0], [mid, 0]], (len(times), 1, 1))
    return shape, width * (sign or -1)


def solve(state, data, times, rigid):
    angles = state.angles.copy()
    for col in angles.T:
        good = np.isfinite(col)
        col[good] = np.unwrap(col[good])
    angles = interpolate(angles, times)
    x = np.column_stack((state.shoulder, interpolate(np.where(state.lengths >= 1, state.lengths, np.nan), times), angles))
    if rigid:
        shape, width = template(state, data, times)
    else:
        shape = interpolate(state.shape, times)
    count = 8 if rigid else 4
    regularizer = motion(times, np.array([6, 6, 5, 5, 14, .18, .21, .24]))
    target = np.nan_to_num(data[:, :count, :2])
    weight = np.nan_to_num(data[:, :count, 2:]) ** 2 / 2

    def project(values):
        p = values.reshape(x.shape)
        if rigid:
            shape[:, LEFT, 1] = np.nan_to_num(width) / p[:, 4]
            shape[:, RIGHT, 1] = -shape[:, LEFT, 1]
        return ArmState(p[:, :2], p[:, 2:5], p[:, 5:], shape).forward()

    def residual(values):
        arm, racket = project(values)
        points = np.concatenate((arm, racket[:, :count-3]), axis=1)
        return np.r_[((points - target) * weight).ravel(), regularizer @ values]

    def jacobian(values):
        # Each angular derivative is the perpendicular from its pivot to the point.
        p = values.reshape(x.shape)
        arm, racket = project(values)
        points = np.concatenate((arm, racket[:, :count-3]), axis=1)
        blocks = np.zeros((len(x), count, 2, 8))
        blocks[:, :, :, :2] = np.eye(2)
        theta = np.cumsum(p[:, 5:], axis=1)
        unit = np.stack((np.cos(theta), np.sin(theta)), axis=2)
        for k in range(3):
            offsets = points[:, k+1:] - arm[:, k:k+1]
            blocks[:, k+1:, :, k+5] = offsets[:, :, ::-1] * [-1, 1]
            blocks[:, k+1:, :, k+2] = unit[:, k:k+1]
        if rigid:
            blocks[:, 3:, :, 4] *= shape[:, :, :1]
        blocks *= weight[:, :, :, None]
        body = bsr_matrix((blocks.reshape(len(x), -1, 8), np.arange(len(x)), np.arange(len(x)+1)))
        return vstack((body, regularizer), format="csr")

    lower = np.full_like(x, -np.inf)
    lower[:, 2:5] = 1e-6
    result = least_squares(residual, x.ravel(), jac=jacobian, loss="soft_l1",
                           x_scale="jac", bounds=(lower.ravel(), np.inf), ftol=1e-5)
    if not result.success:
        raise ValueError(f"Joint fit did not converge. {result.message}")
    return project(result.x)


def support(points, data, times, i):
    """Each point of frame i with its source and a heuristic pixel uncertainty from support age, confidence and fit
    disagreement: (kp, source, correction, uncertainty)."""
    source, errors, uncertainty = [], [], []
    for k, point in enumerate(points):
        seen = np.flatnonzero(np.isfinite(data[:, k, 2]))
        if not len(seen) or not np.isfinite(point).all():
            source.append("unavailable")
            errors.append(None)
            uncertainty.append(None)
            continue
        j = seen[np.argmin(abs(times[seen] - times[i]))]
        age = abs(times[j] - times[i])
        error = float(np.linalg.norm(point - data[i, k, :2])) if j == i else None
        errors.append(error)
        if error is None:
            source.append("filled" if age <= .3 else "projected")
        else:
            source.append("corrected" if error > 2 else "observed")
        uncertainty.append(float(2 / data[j, k, 2] + age * 100 + (error or 0)))
    kp = [[*p.tolist(), 1 / (1 + u / 10)] if u is not None else None for p, u in zip(points, uncertainty)]
    return kp, source, errors, uncertainty


def estimate(arm, points, data, times, i):
    """A racket row in the tracker's format, with the fitted arm."""
    kp, source, errors, uncertainty = support(points, data, times, i)
    butt = kp[HANDLE]
    kp[HANDLE] = [*arm[2].tolist(), butt[2] if butt else 0]
    return {"arm": arm.tolist(), "kp": kp, "handle_estimate": butt, "source": source,
            "correction_px": errors, "uncertainty_px": uncertainty, "tracked": errors[TOP] is None}


def fit(clip, selected, held, edges, *, rigid=False):
    times = np.asarray(clip["seconds"])
    if times.shape != (len(selected),) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Expected finite increasing sample times for the joint fit")
    result = [None] * len(selected)
    wrist = ARM[clip["hand"]][1]
    valid = np.array([bool(row and row[wrist]) for row in clip["smooth"]])
    edges = sorted(set(edges).union(np.flatnonzero(np.diff(valid)) + 1))
    for start, stop in pairwise(edges):
        if not valid[start]:
            continue
        times = np.asarray(clip["seconds"][start:stop])
        pose, data, seed = inputs(clip, start, stop, selected, held)
        state = ArmState.observe(interpolate(pose, times), seed, clip["hand"])
        data[state.lengths[:, 2] < 1, 3 + TOP] = np.nan
        anchors = np.flatnonzero(np.isfinite(data[:, 3 + TOP, 2]) & np.isfinite(state.angles).all(axis=1))
        if not len(anchors):
            continue
        arm, points = solve(state, data.copy(), times, rigid)
        for i in range(anchors[0], anchors[-1]+1):
            row = estimate(arm[i], points[i], data[:, 3:], times, i)
            butt = data[i, 3 + HANDLE, :2]
            row["measured_butt"] = butt.tolist() if np.isfinite(butt).all() else None
            if rigid:
                row["face_ambiguous"] = bool(np.linalg.norm(points[i, LEFT] - points[i, RIGHT]) < 2)
                if row["face_ambiguous"]:
                    for side in (LEFT, RIGHT):
                        row["source"][side] = "unavailable"
                        for key in ("kp", "uncertainty_px", "correction_px"):
                            row[key][side] = None
            result[start+i] = row
    return result
