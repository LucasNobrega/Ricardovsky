"""Ball detection (TLD-0011): TrackNetV3 as trained by RacketVision (Dong et al., AAAI 2026; MIT licence), a U-Net
that sees the background and the last 4 frames and outputs a heatmap of the ball in the last one. Chosen in the
TLD-0011 spike: F1 0.918 on RacketVision's tennis test clips, against 0.867 for WASB and 0.692 for YOLO.
The video and weights in, ball candidates per frame in source pixels out. torch, OpenCV, numpy."""
import hashlib
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

W, H = 512, 288  # the model's input size
SEQ = 4  # frames per input, the last one being the frame the heatmap is for
URL = ("https://huggingface.co/linfeng302/RacketVision-Models/resolve/"
       "a3760773233a0988c9605259743fbdd87c59d3a3/checkpoints/balltrack_best.pth")  # pinned revision
SHA256 = "00d707b9db7a49561c411e4765956e79bcd7c7e20c7a0a535073440b3e972342"


class Conv(nn.Sequential):
    def __init__(self, i, o):
        super().__init__()
        self.conv, self.bn, self.relu = nn.Conv2d(i, o, 3, padding="same", bias=False), nn.BatchNorm2d(o), nn.ReLU()


class Block(nn.Sequential):  # 2 or 3 convs; the attribute names match the checkpoint
    def __init__(self, i, o, n):
        super().__init__()
        for k in range(n):
            self.add_module(f"conv_{k + 1}", Conv(i if k == 0 else o, o))


class TrackNetV3(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.down_block_1, self.down_block_2 = Block(3 * (SEQ + 1), d, 2), Block(d, 2 * d, 2)
        self.down_block_3, self.bottleneck = Block(2 * d, 4 * d, 3), Block(4 * d, 8 * d, 3)
        self.up_block_1, self.up_block_2 = Block(12 * d, 4 * d, 3), Block(6 * d, 2 * d, 2)
        self.up_block_3, self.predictor = Block(3 * d, d, 2), nn.Conv2d(d, SEQ, 1)

    def forward(self, x):
        pool, up = nn.functional.max_pool2d, nn.functional.interpolate
        x1 = self.down_block_1(x)
        x2 = self.down_block_2(pool(x1, 2))
        x3 = self.down_block_3(pool(x2, 2))
        x = self.bottleneck(pool(x3, 2))
        x = self.up_block_1(torch.cat([up(x, scale_factor=2), x3], 1))
        x = self.up_block_2(torch.cat([up(x, scale_factor=2), x2], 1))
        x = self.up_block_3(torch.cat([up(x, scale_factor=2), x1], 1))
        return torch.sigmoid(self.predictor(x))[:, -1]  # trained on the last frame only


def fetch(path):
    """The weights as a plain tensor file at path, downloaded (pinned, checked) and converted once.
    The published checkpoint also pickles a training log (mmengine, numpy); torch's weights-only loader reads it
    with each of those names bound to an inert stub, so no code from the file runs and only the tensors are kept."""
    path = Path(path)
    if path.is_file():
        return path
    raw = path.with_suffix(".download")
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, raw)
    if hashlib.sha256(raw.read_bytes()).hexdigest() != SHA256:
        raw.unlink()
        raise ValueError("the downloaded ball weights do not match their checksum")

    class Inert:
        def __init__(self, *a, **k): pass
        def __call__(self, *a, **k): return Inert()
        def __setstate__(self, s): pass
    names = torch.serialization.get_unsafe_globals_in_checkpoint(raw)
    with torch.serialization.safe_globals([(Inert, n) if n.split(".")[-1][0].isupper() or n.endswith(("ndarray", "dtype"))
                                           else (Inert(), n) for n in names]):
        state = torch.load(raw, map_location="cpu", weights_only=True)["state_dict"]
    torch.save({k.removeprefix("module."): v for k, v in state.items() if isinstance(v, torch.Tensor)}, path)
    raw.unlink()
    return path


def peaks(hm, thr, most=3):
    """[(x, y, score)] in heatmap pixels of the biggest blobs above thr, biggest first."""
    _, lab, stats, cent = cv2.connectedComponentsWithStats((hm > thr).astype(np.uint8))
    big = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:most]
    return [(float(cent[k][0]), float(cent[k][1]), float(hm[lab == k].mean())) for k in big]


def detect(video, weights, cuts=(), thr=0.5, batch=8, progress=None):
    """{frame: [(x, y, conf), ...]} in source pixels: up to 3 ball candidates per frame, biggest first. The background is the median of frames
    sampled over the last ~10 s, restarted at each cut (cuts: frames where a new shot starts)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TrackNetV3().to(dev).eval()
    model.load_state_dict(torch.load(weights, map_location=dev, weights_only=True))
    cap = cv2.VideoCapture(str(video))
    fps, total = cap.get(cv2.CAP_PROP_FPS) or 25.0, max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    sample_every, cut = max(1, round(fps / 3)), set(cuts)
    recent, samples, bg = deque(maxlen=SEQ), deque(maxlen=30), None
    out, pending, i, sx, sy = {}, [], 0, 1.0, 1.0

    def flush():
        x = torch.from_numpy(np.stack([p[1] for p in pending])).to(dev)
        with torch.no_grad():  # fp32: fp16 is slower on the GTX 1060 (Pascal)
            hms = model(x).cpu().numpy()
        for (f, _), hm in zip(pending, hms):
            if c := peaks(hm, thr):
                out[f] = [(round(x * sx, 1), round(y * sy, 1), round(conf, 3)) for x, y, conf in c]
        pending.clear()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            sx, sy = frame.shape[1] / W, frame.shape[0] / H
            small = cv2.resize(frame, (W, H)).astype(np.float32) / 255.0  # BGR, as trained
            if i in cut:
                recent.clear()
                samples.clear()
            if i % sample_every == 0 or not samples:
                samples.append(small)
                if bg is None or len(samples) < 4 or i % round(fps) == 0:  # refreshed about once a second
                    bg = np.median(np.stack(samples), 0)
            recent.append(small)
            seq = [recent[0]] * (SEQ - len(recent)) + list(recent)  # the first frames of a shot repeat the oldest
            pending.append((i, np.concatenate([bg, *seq], 2).transpose(2, 0, 1)))
            if len(pending) == batch:
                flush()
            i += 1
            if progress:
                progress(min(i / total, 0.99))
        if pending:
            flush()
    finally:
        cap.release()
    return out, i, fps, (round(sx * W), round(sy * H))
