"""The pose run: track -> stitch (the near player, and the far one with the court) -> smooth -> who is who -> contract. Video path
in, contract v1 dict out; no DB, no data/ layout.
Its callers are the worker's pose step and the one-shot CLI (python -m ricardovsky.worker pose)."""
import os
import subprocess
from dataclasses import asdict

import cv2
import numpy as np

from ricardovsky.engines.pose.contract import NAMES, contract
from ricardovsky.engines.pose.people import people


class PosePipeline:
    """The players' pose: an estimator, a stitcher and a smoother, chosen by [pose] (TLD-0015); the far player too
    when [pose] players = "both" and the court is known (TLD-0022)."""

    def __init__(self, estimator, stitcher, smoother, motion=False):
        self.motion = motion
        self.estimator, self.stitcher, self.smoother = estimator, stitcher, smoother
        self.params = estimator.params

    def run(self, video, progress=None, ground=None, picks=None):
        """progress(fraction of the metadata frame count, below 1) is called after every frame. ground: the court, for
        the stitcher (PlayerStitcher.stitch), or None. picks: {"near": [(frame, x, y)], "far": [...]}, the owner's
        clicks on each player (#49), or None.
        Returns (keypoints file as a dict, raw (frames, 17, 3), smoothed (frames, 17, 2), frame count in the metadata)."""
        fps, meta_frames, width, height = self.probe(video)
        tick = progress and (lambda n: progress(min(n / max(meta_frames, 1), 0.99)))
        self.k = k = self.stride(fps)
        # Explicit player picks need persistent IDs. Tracking in that case
        # associates people only, and never fills or moves a joint.
        self.independent = not self.motion and not any((picks or {}).values())
        if self.independent:
            boxes, kp, samples = self.estimator.detect(video, tick)
        else:
            boxes, kp, samples = self.estimator.track(video, tick, stride=k)
        # the frames: the last sample is frame (samples - 1) k; the metadata's count when it agrees, else up to k - 1
        # trailing frames stay unseen
        frames = meta_frames if (samples - 1) * k < meta_frames <= samples * k else samples * k
        picks = picks or {}

        def player(half):
            """The stitcher runs on the samples (its seconds at fps / k), its result spread to the frames."""
            g = ground and (lambda fs, pts: ground([f * k for f in fs], pts))
            pk = [(round(f / k), x, y) for f, x, y in picks.get(half, ())]
            raw, switches = self.player(boxes, kp, samples, fps / k, g, half, pk)
            out = np.full((frames, len(NAMES), 3), np.nan)
            out[::k] = raw[:len(out[::k])]
            return out, [s * k for s in switches]

        def coordinates(points, cuts):
            if self.motion:
                return self.smoother.smooth(points, fps, cuts=cuts)
            return np.where(points[..., 2:] >= self.params.conf, points[..., :2], np.nan)

        raw, switches = player("near")
        sm = coordinates(raw, switches)
        far, who = None, None
        if self.params.players == "both" and ground:
            far_raw, far_switches = player("far")
            who = people(video, (raw, switches), (far_raw, far_switches), self.params.conf)  # TLD-0035
            far = far_raw, coordinates(far_raw, far_switches), far_switches, who[1]
        doc = contract(video, fps, width, height, raw, sm, self.record(), switches, far, who and who[0])
        if not self.motion:
            # Keep all candidates, including people rejected by player selection.
            doc["detections"] = [[] for _ in range(frames)]
            for (tid, f), joints in kp.items():
                pts = [[round(float(v), 2) for v in p] if np.isfinite(p).all() else None for p in joints]
                doc["detections"][f].append({"box": boxes[tid][f], "kp": pts})
        return doc, raw, sm, meta_frames

    def stride(self, fps):
        """Pose on every k-th frame: a 60 fps video at max_fps 30 takes half the time; 1 below 1.5 x max_fps."""
        return max(1, round(fps / self.params.max_fps)) if self.motion and self.params.max_fps else 1

    @staticmethod
    def probe(video):
        cap = cv2.VideoCapture(video)
        fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if not fps > 0:
            raise ValueError(f"OpenCV can't read {os.path.basename(video)}")
        return fps, frames, width, height

    def player(self, boxes, kp, frames, fps, ground=None, half="near", picks=()):
        """The stitched player's raw keypoints (frames, 17, 3), NaN when absent, and the id switches."""
        raw, switches = np.full((frames, len(NAMES), 3), np.nan), []
        if self.independent:
            rows = [(i, tid, box) for tid, track in boxes.items() for i, box in track.items()]
            areas = np.zeros(frames)
            far = np.zeros(len(rows), dtype=bool)
            if ground and rows:
                far = ground([i for i, _, _ in rows], [(x, y + h/2) for _, _, (x, y, _, h) in rows])[:, 1] > 0
            for (i, tid, (_, _, w, h)), other in zip(rows, far):
                if other == (half == "far") and w*h > areas[i]:
                    raw[i], areas[i] = kp[tid, i], w*h
        elif boxes:
            chosen, switches = self.stitcher.stitch(boxes, fps, ground, half, picks)
            for i, tid in chosen.items():
                raw[i] = kp[tid, i]
        return raw, switches

    def record(self):
        commit = subprocess.run(["git", "describe", "--always", "--dirty"], check=False, capture_output=True, text=True,
                                cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
        return {**asdict(self.params), "stride": self.k, "model": os.path.basename(self.params.model),
                "ultralytics": self.estimator.version(), "motion_corrections": self.motion,
                "tracker": None if self.independent else self.params.tracker,
                "stitcher": "largest" if self.independent else self.stitcher.name,
                "smoother": self.smoother.name if self.motion else "none", "commit": commit}
