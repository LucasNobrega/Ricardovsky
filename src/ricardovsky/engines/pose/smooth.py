"""Time: drop low-confidence points, fill short gaps, zero-lag Savitzky-Golay per joint."""
import numpy as np

from ricardovsky.engines.pose.base import Smoother
from ricardovsky.registry import register


@register("pose.smoother", "savitzky_golay")
class SavitzkyGolaySmoother(Smoother):
    """Zero-lag offline smoothing. Savitzky-Golay keeps the peaks of fast motion (wrist at contact) far better than a
    moving average. params.window_s is the calibration knob: bigger = smoother but flattens the swing."""

    def smooth(self, kps, fps, cuts=()):
        """cuts: frames where the tracked id changes (stitch's switches). Each segment is smoothed on its own, so a
        camera cut is never interpolated or blended across (the player is somewhere else after it)."""
        if len(cuts):
            return np.concatenate([self.smooth(s, fps) for s in np.split(kps, cuts)])
        out = np.full(kps.shape[:2] + (2,), np.nan)
        for j in range(kps.shape[1]):
            self.joint(kps[:, j], out[:, j], fps)
        return out

    def joint(self, kp, out, fps):
        """One joint's (frames, 3) into out (frames, 2): good points kept, short gaps filled, each run smoothed."""
        # here, not at the top: the catalog stays cheap (the app has no scipy)
        from scipy.signal import savgol_filter
        p, t = self.params, np.arange(len(kp))
        ok = kp[:, 2] >= p.conf
        if ok.sum() < 2:
            out[ok] = kp[ok, :2]  # retain a single measured sample between two identity changes
            return
        fill = self.fillable(ok, t, int(p.max_gap_s * fps))
        for c in range(2):
            out[fill, c] = np.interp(t[fill], t[ok], kp[ok, c])
        window = max(5, int(p.window_s * fps) | 1)  # odd, at least 5 frames
        edges = np.flatnonzero(np.diff(np.r_[0, fill.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):  # each contiguous run separately, so long gaps stay gaps
            if b - a >= window:
                out[a:b] = savgol_filter(out[a:b], window, p.polyorder, axis=0)

    @staticmethod
    def fillable(ok, t, max_gap):
        """The good frames and the missing ones inside a gap of at most max_gap frames."""
        # gap length at each missing frame: frames since the previous good point + frames until the next one
        prev = np.maximum.accumulate(np.where(ok, t, -1))
        nxt = np.minimum.accumulate(np.where(ok, t, len(t))[::-1])[::-1]
        return ok | ((prev >= 0) & (nxt < len(t)) & (nxt - prev - 1 <= max_gap))


LIMBS = ((5, 7), (6, 8), (7, 9), (8, 10), (11, 13), (12, 14), (13, 15), (14, 16))


def body_scale(xy):
    """Estimate local zoom from shoulder to hip, falling back to the other side."""
    from scipy.ndimage import median_filter

    sides = np.linalg.norm(xy[:, [5, 6]] - xy[:, [11, 12]], axis=2)
    height = np.fmax(sides[:, 0], sides[:, 1])
    seen = np.flatnonzero(height > 1)
    if not len(seen):
        return None
    return median_filter(np.interp(np.arange(len(xy)), seen, height[seen]), 5, mode="nearest")


def limits(xy, scale):
    """Upper bounds only. A bone can project to almost zero when facing the camera."""
    for parent, child in LIMBS:
        length = np.linalg.norm(xy[:, child] - xy[:, parent], axis=1)
        relative = length / scale
        good = relative[np.isfinite(relative) & (relative > 0)]
        if len(good) >= 5:
            # Leave room for extension even if this limb was usually foreshortened.
            cap = np.clip(1.5 * np.percentile(good, 75), .85, 1.6)
            yield parent, child, cap * scale


def blend(raw, smooth, scale, fps):
    """Trust high-confidence observations most during fast motion. Leave interpolated samples alone."""
    from scipy.ndimage import maximum_filter1d

    if len(raw) < 2:
        return smooth
    step = np.linalg.norm(np.diff(smooth, axis=0), axis=2)
    speed = np.fmax(np.pad(step, ((1, 0), (0, 0))), np.pad(step, ((0, 1), (0, 0)))) * fps / scale[:, None]
    # At the apex of a swing the instantaneous speed can be zero.
    speed = maximum_filter1d(np.nan_to_num(speed), 2 * max(1, round(.04 * fps)) + 1, axis=0)
    weight = np.clip((speed - 1.) / 5., 0, 1) * np.clip(raw[:, :, 2], 0, 1)
    delta = raw[:, :, :2] - smooth
    return smooth + np.nan_to_num(weight[..., None] * delta)


@register("pose.smoother", "adaptive")
class AdaptiveSmoother(SavitzkyGolaySmoother):
    """Reject extreme limb extensions before interpolation, then bound remaining overshoot."""

    def smooth(self, kps, fps, cuts=()):
        if len(cuts):
            return np.concatenate([self.smooth(part, fps) for part in np.split(kps, sorted(set(cuts)))])
        raw = kps.astype(float, copy=True)
        raw[(raw[:, :, 2] < self.params.conf) | ~np.isfinite(raw).all(2)] = np.nan
        scale = body_scale(raw[:, :, :2])
        if scale is None:
            return super().smooth(raw, fps)
        bounds = list(limits(raw[:, :, :2], scale))
        for parent, child, cap in bounds:
            length = np.linalg.norm(raw[:, child, :2] - raw[:, parent, :2], axis=1)
            raw[length > cap, child] = np.nan
        out = blend(raw, super().smooth(raw, fps), scale, fps)
        for parent, child, cap in bounds:
            direction = out[:, child] - out[:, parent]
            length = np.linalg.norm(direction, axis=1)
            over = length > cap
            out[over, child] = out[over, parent] + direction[over] * (cap[over] / length[over])[:, None]
        return out
