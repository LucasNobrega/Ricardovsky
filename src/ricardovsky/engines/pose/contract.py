"""Contract v1: the pose file the engine writes and the Labelling page draws (docs/architecture.md#pipeline).
The interface between the engine and the UI: a change to its keys or meaning is a new VERSION. "far" (TLD-0022) was
added to v1: a new key, the others unchanged, and a reader that ignores it reads the near player as before. So was
"people" (TLD-0035), on each track when both are tracked: [[first frame, last frame, person 0 or 1]], one per segment."""
import os

import numpy as np

VERSION = 1
NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
         "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


def contract(video, fps, width, height, raw, smoothed, params, id_switches, far=None, people=None):
    """The keypoints file, contract v1: one entry per frame, 17 points each, null = unseen or below conf; raw and smooth
    are the near player's. far: (raw, smoothed, id_switches, people) of the far player, or None (not tracked, or no
    court). people: the near track's segments' persons, or None."""
    def pts(a, keep):
        return [[[round(float(v), 2) for v in p] if keep(p) else None for p in f] for f in a]

    def player(raw, smoothed, switches, people=None):
        return {"id_switches": [int(i) for i in switches], **({"people": people} if people is not None else {}),
                "raw": pts(raw, lambda p: p[2] >= params["conf"]),  # NaN >= conf is False
                "smooth": pts(smoothed, lambda p: not np.isnan(p).any())}
    return {"version": VERSION, "video": os.path.basename(video), "fps": fps, "frames": len(raw),
            "width": width, "height": height, "keypoints": NAMES, "skeleton": [list(e) for e in SKELETON],
            "params": params, **player(raw, smoothed, id_switches, people), "far": far and player(*far)}
