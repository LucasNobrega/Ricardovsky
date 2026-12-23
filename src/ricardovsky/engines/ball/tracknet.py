"""Ball detection (TLD-0011): TrackNetV3 as trained by RacketVision (Dong et al., AAAI 2026; MIT licence), a U-Net
that sees the background and the last 4 frames and outputs a heatmap of the ball in the last one. Chosen in the
TLD-0011 spike: F1 0.918 on RacketVision's tennis test clips, against 0.867 for WASB and 0.692 for YOLO.
The video and weights in, ball candidates per frame in source pixels out. OpenCV, numpy; torch in tracknet_model."""
import hashlib
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from ricardovsky.engines.ball.base import BallDetector
from ricardovsky.engines.ball.colour import ColourTrack
from ricardovsky.registry import register

W, H = 512, 288  # the model's input size
SEQ = 4  # frames per input, the last one being the frame the heatmap is for


@dataclass(frozen=True)
class TrackNetParams:
    thr: float = 0.5  # heatmap threshold of a candidate blob
    colour: bool = True  # add moving, round yellow-green candidates in close-ups
    batch: int = 8  # frames per GPU batch (16 runs out of the GTX 1060's memory)
    weights: str = ""  # a file in data/models, of any width (make train-ball, TLD-0045); "": RacketVision's


class Background:
    """The median of frames sampled over the last ~10 s, refreshed about once a second, restarted at each cut; and the
    last SEQ frames. Each frame's model input is the background then those frames. All torch, on the model's device:
    a frame is uploaded once, as bytes, and the median runs where the model does."""

    def __init__(self, fps, dev="cpu"):
        self.dev = dev
        self.fps, self.sample_every = fps, max(1, round(fps / 3))
        self.recent, self.samples, self.bg = deque(maxlen=SEQ), deque(maxlen=30), None

    def input(self, i, small, cut):
        """The (15, H, W) input for frame i (small: BGR bytes at W x H); cut: a new shot starts at i."""
        import torch

        small = torch.from_numpy(small).to(self.dev).permute(2, 0, 1).float() / 255  # BGR, as trained
        if cut:
            self.recent.clear()
            self.samples.clear()
        if i % self.sample_every == 0 or not self.samples:
            self.samples.append(small)
            if self.bg is None or len(self.samples) < 4 or i % round(self.fps) == 0:
                s, n = torch.stack(tuple(self.samples)).sort(0).values, len(self.samples)
                self.bg = (s[(n - 1) // 2] + s[n // 2]) / 2
        self.recent.append(small)
        seq = [self.recent[0]] * (SEQ - len(self.recent)) + list(self.recent)  # the first frames of a shot repeat the oldest
        return torch.cat([self.bg, *seq])


@register("ball.detector", "tracknet_v3")
class TrackNetV3Detector(BallDetector):
    colour_type = ColourTrack
    Params = TrackNetParams
    URL = ("https://huggingface.co/linfeng302/RacketVision-Models/resolve/"
           "a3760773233a0988c9605259743fbdd87c59d3a3/checkpoints/balltrack_best.pth")  # pinned revision
    SHA256 = "00d707b9db7a49561c411e4765956e79bcd7c7e20c7a0a535073440b3e972342"
    FILE = "racketvision_balltrack.weights.pt"

    def weights(self, models):
        from ricardovsky.engines.ball import tracknet_model

        if self.params.weights:
            self.own = models / self.params.weights
            if not self.own.is_file():
                raise FileNotFoundError(f"[ball] weights: no {self.own} (make train-ball trains one; \"\" is RacketVision's)")
            return self.own
        return tracknet_model.fetch(models / self.FILE, self.URL, self.SHA256)

    def record(self):
        if self.params.weights:
            return {"ball_model": self.params.weights, "ball_sha256": hashlib.sha256(self.own.read_bytes()).hexdigest(),
                    "ball_colour": self.params.colour}
        return {"ball_model": self.URL, "ball_sha256": self.SHA256, "ball_colour": self.params.colour}

    @staticmethod
    def peaks(hm, thr, most=3):
        """[(x, y, score)] in heatmap pixels of the biggest blobs above thr, biggest first."""
        _, lab, stats, cent = cv2.connectedComponentsWithStats((hm > thr).astype(np.uint8))
        big = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:most]
        return [(float(cent[k][0]), float(cent[k][1]), float(hm[lab == k].mean())) for k in big]

    def detect(self, video, weights, cuts=(), progress=None, stride=1):
        """Up to 3 candidates per frame. The frames go to the GPU in batches. With a stride the net still reads the last
        4 consecutive frames, as trained: it only answers less often."""
        from ricardovsky.engines.ball import tracknet_model

        model, dev = tracknet_model.load(weights)
        cap = cv2.VideoCapture(str(video))
        fps, total = cap.get(cv2.CAP_PROP_FPS) or 25.0, max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.out, self.pending, self.scale = {}, [], (1.0, 1.0)
        bg, cut, i = Background(fps, dev), set(cuts), 0
        colour = self.colour_type() if self.params.colour else None
        try:
            while (frame := cap.read()[1]) is not None:
                self.scale = frame.shape[1] / W, frame.shape[0] / H
                resized = cv2.resize(frame, (W, H))
                x = bg.input(i, resized, i in cut)  # every frame: the next answers read it
                if i % stride == 0:
                    if colour:
                        colour.add(i, resized, i in cut)
                    self.pending.append((i, x))
                if len(self.pending) == self.params.batch:
                    self.flush(model, dev)
                i += 1
                if progress:
                    progress(min(i / total, 0.99))
            if self.pending:
                self.flush(model, dev)
        finally:
            cap.release()
        sx, sy = self.scale
        candidates = colour.merge(self.out, self.scale) if colour else self.out
        return candidates, i, fps, (round(sx * W), round(sy * H))

    def flush(self, model, dev):
        from ricardovsky.engines.ball import tracknet_model

        sx, sy = self.scale
        hms = tracknet_model.heatmaps(model, [p[1] for p in self.pending])
        for (f, _), hm in zip(self.pending, hms):
            if c := self.peaks(hm, self.params.thr):
                self.out[f] = [(round(x * sx, 1), round(y * sy, 1), round(conf, 3)) for x, y, conf in c]
        self.pending.clear()
