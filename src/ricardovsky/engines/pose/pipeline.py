"""The pose run: track -> stitch (the near player, and the far one with the court) -> smooth -> who is who -> contract. Video path
in, contract v1 dict out; no DB, no data/ layout.
Its callers are the worker's pose step and the one-shot CLI (python -m ricardovsky.worker pose)."""
import os
import subprocess
from dataclasses import asdict

import cv2
import numpy as np

from ricardovsky.engines import between
from ricardovsky.engines.pose.contract import NAMES, contract, has_player, unfollowed
from ricardovsky.engines.pose.people import people
from ricardovsky.engines.pose.stitch import HeightStitcher


class PosePipeline:
    """The players' pose: an estimator, a stitcher and a smoother, chosen by [pose] (TLD-0015); the far player too
    when [pose] players = "both" and the court is known (TLD-0022)."""

    def __init__(self, estimator, stitcher, smoother):
        self.estimator, self.stitcher, self.smoother = estimator, stitcher, smoother
        self.params = estimator.params

    def run(self, video, progress=None, ground=None, picks=None):
        """progress(fraction of the metadata frame count, below 1) is called after every frame. ground: the court, for
        the stitcher (PlayerStitcher.stitch), or None. picks: {"near": [(frame, x, y)], "far": [...]}, the owner's
        clicks on each player (#49), or None; those on nobody are listed in params.picks_missed. Raises ValueError when
        nobody is found, or no click is on a person: the caller has nothing to save, and an earlier file stays.
        Returns (keypoints file as a dict, raw (frames, 17, 3), smoothed (frames, 17, 2), frame count in the metadata)."""
        fps, meta_frames, width, height = self.probe(video)
        models = getattr(self.estimator, "models", None)
        hands = self.params.hands and models is not None and (models / "hand_landmarker.task").is_file()
        share = .75 if hands else 1.
        tick = progress and (lambda n: progress(share * min(n / max(meta_frames, 1), 0.99)))
        self.k = k = self.stride(fps)
        boxes, kp, samples = self.estimator.track(video, tick, stride=k)
        # the frames: the last sample is frame (samples - 1) k; the metadata's count when it agrees, else up to k - 1
        # trailing frames stay unseen
        frames = meta_frames if (samples - 1) * k < meta_frames <= samples * k else samples * k
        picks = {half: (picks or {}).get(half, []) for half in ("near", "far")}
        # the sample shown at the click, as the page's measured(): rounding up could pass the last one
        clicks = {half: [(f // k, x, y) for f, x, y in p] for half, p in picks.items()}

        def player(half):
            """The stitcher runs on the samples (its seconds at fps / k), its result spread to the frames."""
            g = ground and (lambda fs, pts: ground([f * k for f in fs], pts))
            raw, switches = self.player(boxes, kp, samples, fps / k, g, half, clicks[half])
            out = np.full((frames, len(NAMES), 3), np.nan)
            out[::k] = raw[:len(out[::k])]
            return out, [s * k for s in switches]
        raw, switches = player("near")
        sm = self.smooth(raw, fps, switches)
        far, who = None, None
        if self.params.players == "both" and ground:
            far_raw, far_switches = player("far")
            who = people(video, (raw, switches), (far_raw, far_switches), self.params.conf)  # TLD-0035
            far = far_raw, self.smooth(far_raw, fps, far_switches), far_switches, who[1]
        doc = contract(video, fps, width, height, raw, sm, self.record(), switches, far, who and who[0])
        missed = doc["params"]["picks_missed"] = {half: [
            p for p, click in zip(picks[half], clicks[half])
            if (half == "far" and not far) or HeightStitcher.under(boxes, *click) is None] for half in picks}
        # the far player alone is a result only when nobody was selected as the near one
        found = has_player(doc) or (far and not picks["near"] and has_player(doc["far"]))
        if not found or (any(picks.values()) and missed == picks):
            raise ValueError(unfollowed(doc) or "no player found in any frame: select the player, then run Body pose again")
        if hands:
            from ricardovsky.engines.pose.grip import CudaGripEstimator, GripEstimator

            def hand_progress(n):
                if progress:
                    progress(share + (1-share) * min(n / frames, .99))

            finder = CudaGripEstimator if self.params.hand_net == "cuda" else GripEstimator
            hits = finder(models).detect(video, doc, hand_progress)
            if hits is not None:
                doc["hands"] = hits
        doc["params"]["hands"] = "hands" in doc
        return doc, raw, sm, meta_frames

    def smooth(self, raw, fps, cuts):
        return self.smoother.smooth(raw, fps, cuts=cuts)

    def stride(self, fps):
        """Pose on every k-th frame: a 60 fps video at max_fps 30 takes half the time; 1 below 1.5 x max_fps."""
        return between.stride(fps, self.params.max_fps)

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
        if boxes:
            chosen, switches = self.stitcher.stitch(boxes, fps, ground, half, picks)
            for i, tid in chosen.items():
                raw[i] = kp[tid, i]
        return raw, switches

    def record(self):
        commit = subprocess.run(["git", "describe", "--always", "--dirty"], check=False, capture_output=True, text=True,
                                cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
        return {**asdict(self.params), "stride": self.k, "model": os.path.basename(self.params.model),
                "ultralytics": self.estimator.version(), "stitcher": self.stitcher.name,
                "smoother": self.smoother.name, "commit": commit}
