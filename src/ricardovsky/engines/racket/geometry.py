"""Image-space plausibility checks. Never move a keypoint or infer a missing measurement."""
from dataclasses import dataclass

import numpy as np

from ricardovsky.engines.racket.track import NoParams
from ricardovsky.registry import Strategy, register


@dataclass(frozen=True)
class GeometryParams:
    kp_conf: float = .3


@register("racket.validator", "off")
class NoValidation(Strategy):
    Params = NoParams

    def check(self, row):
        return None


@register("racket.validator", "geometry")
class GeometryValidator(Strategy):
    Params = GeometryParams

    def check(self, row):
        points = list(row["kp"])
        if "handle_estimate" in row:
            points[2] = row["handle_estimate"]
        return validate(points, self.params.kp_conf)


def validate(kp, confidence=.3):
    """Check the shaft and head in units of projected tip-to-butt length.

    Edge-on heads can be narrow or tilted. Require opposite sides only when
    both offsets clear the pixel tolerance. These thresholds are heuristics.
    """
    unknown = {"status": "unknown", "issues": []}
    if kp is None or len(kp) != 5:
        return unknown
    points = np.array([p if p is not None else [np.nan]*3 for p in kp], float)
    seen = np.isfinite(points).all(axis=1) & (points[:, 2] >= confidence)
    if not seen[:3].all():
        return unknown
    tip, base, handle = points[:3, :2]
    axis = handle - tip
    length = np.linalg.norm(axis)
    if length < 2:
        return {"status": "invalid", "issues": ["collapsed axis"]}
    unit = axis / length
    normal = np.array([-unit[1], unit[0]])
    tolerance = max(2., .06 * length)
    head = (base - tip) @ unit
    error = abs((base - tip) @ normal)
    issues = []
    if not 0 < head < length:
        issues.append("base outside shaft")
    if error > tolerance:
        issues.append("bent shaft")
    if seen[3:].all():
        offsets = (points[3:, :2] - tip) @ normal
        if min(offsets) > 2 or max(offsets) < -2:
            issues.append("head sides on same side")
        along = (points[3:, :2] - tip) @ unit
        # Perspective preserves the crossing of the two head chords, but
        # either side point may project beyond the tip or base.
        if offsets[0] * offsets[1] < 0:
            crossing = np.average(along, weights=np.abs(offsets[::-1]))
            outside = not -tolerance <= crossing <= head + tolerance
        else:
            outside = max(along) < -tolerance or min(along) > head + tolerance
        if outside:
            issues.append("sides outside head")
    status = "invalid" if issues else "valid" if seen.all() else "unknown"
    return {"status": status, "issues": issues, "axis_error_px": round(float(error), 2)}
