"""Time: drop low-confidence points, fill short gaps, zero-lag Savitzky-Golay per joint."""
import numpy as np
from scipy.signal import savgol_filter


def smooth(kps, fps, conf=0.5, max_gap_s=0.25, window_s=0.15, polyorder=2, cuts=()):
    """Zero-lag offline smoothing: drop low-confidence points, fill short gaps, Savitzky-Golay per joint.

    cuts: frames where the tracked id changes (stitch's switches). Each segment is smoothed on its own, so
    a camera cut is never interpolated or blended across (the player is somewhere else after it).

    Savitzky-Golay keeps the peaks of fast motion (wrist at contact) far better than a moving average.
    window_s is the calibration knob: bigger = smoother but flattens the swing.
    """
    if len(cuts):
        return np.concatenate([smooth(s, fps, conf, max_gap_s, window_s, polyorder) for s in np.split(kps, cuts)])
    out = np.full(kps.shape[:2] + (2,), np.nan)
    t = np.arange(len(kps))
    window = max(5, int(window_s * fps) | 1)  # odd, at least 5 frames
    max_gap = int(max_gap_s * fps)
    for j in range(kps.shape[1]):
        ok = kps[:, j, 2] >= conf
        if ok.sum() < 2:
            continue
        # gap length at each missing frame: frames since the previous good point + frames until the next one
        prev = np.maximum.accumulate(np.where(ok, t, -1))
        nxt = np.minimum.accumulate(np.where(ok, t, len(t))[::-1])[::-1]
        fill = ok | ((prev >= 0) & (nxt < len(t)) & (nxt - prev - 1 <= max_gap))
        for c in range(2):
            out[fill, j, c] = np.interp(t[fill], t[ok], kps[ok, j, c])
        # smooth each contiguous run separately so long gaps stay gaps
        edges = np.flatnonzero(np.diff(np.r_[0, fill.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= window:
                out[a:b, j] = savgol_filter(out[a:b, j], window, polyorder, axis=0)
    return out
