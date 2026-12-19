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
