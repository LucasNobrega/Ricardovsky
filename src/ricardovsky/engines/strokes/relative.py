"""Groundstroke side in the dominant-hand convention used by RuleStrokeSpotter.body."""
import numpy as np


def lateral(body, frame):
    """Screen projection of the player's dominant side. Reject foreshortened axes."""
    pts, scale = body.pts[frame], body.torso[frame]
    down = body.hips[frame] - body.shoulders[frame]
    if not np.isfinite(down).all() or np.linalg.norm(down) < 1:
        return None
    across = np.array([down[1], -down[0]]) / np.linalg.norm(down)
    if body.view in ("front", "rear"):
        return -across if body.view == "front" else across
    # Hips rotate less than shoulders during the follow-through. Eyes are a last resort.
    for left, right, minimum in [(11, 12, .20), (5, 6, .30), (1, 2, .08)]:
        width = (pts[right] - pts[left]) @ across
        if abs(width) >= minimum * scale:
            return across * np.sign(width)
    return None


def forehand(body, frame, ball=None, ball_side=.30):
    """Contact on the dominant side is a forehand. Keep uncertain profiles unknown."""
    scale = body.torso[frame]
    wrist, other = body.racket[frame], body.other[frame]
    row = body.rackets[frame] if frame < len(body.rackets) else None
    grips = row.get("grips", {}) if row and not row.get("tracked") and not row.get("inferred") else {}
    if len(grips) == 2 or np.linalg.norm(wrist - other) < .35 * scale:
        return False
    axis = lateral(body, frame)
    if axis is None:
        return None
    grip = grips.get(body.hand)
    if grip is not None and body.hand == "left":
        grip = [body.width - grip[0], grip[1]]
    for point, threshold in [(ball, ball_side), (grip, .18), (wrist, .22), (body.measured[frame], .4)]:
        if point is None:
            continue
        side = (point - body.hips[frame]) @ axis / scale
        if abs(side) >= threshold:
            return bool(side > 0)
    # Near the midline the separation of the hands can still disambiguate a swing.
    spread = (wrist - other) @ axis / scale
    return None if not np.isfinite(spread) else bool(spread > body.fh_spread)


def dominant_hand(declared, objects):
    """Keep the historical right-hand default unless single-hand contacts agree."""
    if declared:
        return declared
    votes = {"right": 0, "left": 0}
    for row in (objects or {}).get("racket") or []:
        if not row or row.get("tracked") or row.get("inferred"):
            continue
        grips = row.get("grips", {})
        if len(grips) == 1:
            votes[next(iter(grips))] += 1
    return "left" if votes["left"] >= max(3, 3 * votes["right"]) else "right"
