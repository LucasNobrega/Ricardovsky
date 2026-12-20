"""The learned stroke spotter (TLD-0031): a small temporal convolution net reads the near player's pose and labels every
frame none or a stroke type; each run of stroke frames is a stroke. The contact inside it is fusion's (the ball's turn
at the racket, else the wrist-speed peak, TLD-0016), so the net says what and when, the ball says the exact frame.
features() and runs() are numpy; the net is torch, imported when it runs (the catalog stays cheap for the app)."""
from dataclasses import dataclass

import numpy as np

from ricardovsky.engines.strokes.base import TYPES
from ricardovsky.engines.strokes.fusion import FusionParams, FusionStrokeSpotter
from ricardovsky.registry import register

CLASSES = ["none", *TYPES]  # what the net labels each frame
AS_TYPE = {"forehand_volley": "unknown", "backhand_volley": "unknown", "overhead": "unknown"}  # labelling-only types
FPS = 25  # every video is resampled to this rate, so 50 and 60 fps look the same
L_SH, R_SH, L_HIP, R_HIP = 5, 6, 11, 12
SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]  # COCO left <-> right
N_FEATURES = 17 * 5  # per joint: x, y, seen, dx, dy
N_CUES = 3  # the rules' when (TLD-0033 step 2): a peak at each fusion contact, the same when the ball turned there, wrist speed
CUE_S = 0.1  # the peaks' Gaussian sigma, seconds
CUE_V = 10.0  # wrist speed in units of this many torso lengths per second
FILE = "strokes-tcn.pt"  # in data/models/
DILATIONS = (1, 2, 4, 8, 16)  # receptive field 1 + 2 x 31 = 63 frames, 2.5 s at 25 fps


def resample(n, fps):
    """The source frame nearest each 25 fps tick, over a video of n frames."""
    return np.minimum(np.round(np.arange(int(n / fps * FPS)) * fps / FPS).astype(int), max(n - 1, 0))


def features(pose, hand):
    """(frames at 25 fps, N_FEATURES) float32: the 17 keypoints centred on the hips and scaled by the torso (zoom and
    place drop out), mirrored for a left-hander (the racket hand always on the right), a seen flag (a missing joint is
    0, 0, unseen, not a position) and the frame-to-frame motion."""
    n = len(pose["smooth"])
    p = np.full((n, 17, 2), np.nan)
    for f, j in enumerate(pose["smooth"]):
        for k, pt in enumerate(j or []):
            if pt:
                p[f, k] = pt[:2]
    p = p[resample(n, pose["fps"])]
    if hand == "left":
        p[..., 0] *= -1
        p = p[:, SWAP]
    hips, shoulders = p[:, [L_HIP, R_HIP]].mean(axis=1), p[:, [L_SH, R_SH]].mean(axis=1)
    torso = np.linalg.norm(shoulders - hips, axis=1)
    ref = np.nanmedian(torso) if np.isfinite(torso).any() else 1.0
    torso = np.where(torso > 1, torso, ref)  # an unseen torso: the video's usual one
    x = (p - hips[:, None]) / torso[:, None, None]  # NaN everywhere when the hips are unseen: nothing to centre on
    seen = np.isfinite(x[..., 0])
    x = np.where(seen[..., None], x, 0.0)
    d = np.diff(x, axis=0, prepend=x[:1]) * (seen & np.roll(seen, 1, axis=0))[..., None]
    return np.concatenate([x, seen[..., None], d], axis=2).reshape(len(x), -1).astype(np.float32)


def cues(spotter, pose, hand, objects=None):
    """(frames at 25 fps, N_CUES) float32, the rules' when as the net's input (TLD-0033 step 2): a Gaussian peak at each
    of fusion's contacts, the same peak where the ball turned at the racket there (contact_from "ball"), and the faster
    wrist's speed (0 unseen). spotter: a FusionStrokeSpotter, its settings the rules'."""
    n, fps = len(pose["smooth"]), pose["fps"]
    t = resample(n, fps) / fps
    out = np.zeros((len(t), N_CUES), np.float32)
    for s in FusionStrokeSpotter.detect(spotter, pose, hand, objects):
        g = np.exp(-0.5 * ((t - s["contact_s"]) / CUE_S) ** 2)
        out[:, 0] = np.maximum(out[:, 0], g)
        if s.get("contact_from") == "ball":
            out[:, 1] = np.maximum(out[:, 1], g)
    v = FusionStrokeSpotter.body(spotter, pose, hand, objects).v[resample(n, fps)] / CUE_V
    out[:, 2] = np.where(np.isfinite(v), v, 0.0)
    return out


def targets(labels, n, ignore=3):
    """(n,) class per 25 fps frame from the labels [{type, start_s, end_s}]: none outside them, ignore (-100) for
    `ignore` frames either side of every edge (live labels are 0.1-0.2 s noisy there, TLD-0030)."""
    y = np.zeros(n, np.int64)
    for s in labels:
        a, e = round(s["start_s"] * FPS), round(s["end_s"] * FPS) + 1
        y[max(a, 0):max(min(e, n), 0)] = CLASSES.index(AS_TYPE.get(s["type"], s["type"]))
    for s in labels:
        for edge in (round(s["start_s"] * FPS), round(s["end_s"] * FPS) + 1):
            y[max(edge - ignore, 0):max(min(edge + ignore, n), 0)] = -100
    return y


def runs(prob, threshold=0.5, min_len=8):
    """[(start, end, class)] at 25 fps from (frames, classes) probabilities: a run is where P(none) < threshold for
    min_len frames or more; its class is the stroke type with the highest mean probability over it."""
    stroke = prob[:, 0] < threshold
    e = np.flatnonzero(np.diff(np.r_[0, stroke.astype(int), 0]))
    return [(int(a), int(b), CLASSES[1 + int(np.argmax(prob[a:b, 1:].mean(axis=0)))])
            for a, b in zip(e[::2], e[1::2]) if b - a >= min_len]


def network(width=64, inputs=N_FEATURES):
    """The temporal convolution net: features (and cues: inputs N_FEATURES + N_CUES) as channels, dilated convolutions over time, a class per frame. ~70k
    parameters; fully convolutional, so a whole video runs at once."""
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.conv, self.norm = nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.BatchNorm1d(width)

        def forward(self, x):
            return x + torch.relu(self.norm(self.conv(x)))

    return nn.Sequential(nn.Conv1d(inputs, width, 1), *(Block(d) for d in DILATIONS), nn.Dropout(0.2),
                         nn.Conv1d(width, len(CLASSES), 1))


def predict(net, x):
    """(frames, classes) probabilities for a (frames, features) sequence."""
    import torch

    net.eval()
    with torch.no_grad():
        return torch.softmax(net(torch.from_numpy(x).T[None]), dim=1)[0].T.numpy()


@dataclass(frozen=True)
class LearnedParams(FusionParams):
    weights: str = ""  # the net's file; empty: strokes-tcn.pt in the data folder's models/, where make promote-model installs it
    threshold: float = 0.5  # a frame is part of a stroke when P(none) is below this
    min_run_s: float = 0.3  # a shorter run is noise, not a stroke


@register("strokes.spotter", "learned")
class LearnedStrokeSpotter(FusionStrokeSpotter):
    """The net's runs for what and when; fusion's contact inside each run (the ball's turn, else the wrist-speed peak)."""

    Params = LearnedParams
    models = None  # the data folder's models/: the composition root (app.py) sets it, engines don't know data/

    def __init__(self, params=None, net=None):
        super().__init__(params)
        self.net = net  # loaded from params.weights on the first detect when None

    def load(self):
        if self.net is None:
            import torch

            path = self.params.weights or (self.models / FILE if self.models else None)
            if path is None:
                raise ValueError("learned spotter: no weights ([strokes] weights, or the app's models folder)")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.net = network(saved["width"], saved.get("inputs", N_FEATURES))
            self.net.load_state_dict(saved["state"])
        return self.net

    def prob(self, net, pose, hand, objects=None):
        """(frames at 25 fps, classes): the net on the pose, and on the rules' cues when it was trained with them."""
        x = features(pose, hand)
        if next((m.in_channels for m in net.modules() if hasattr(m, "in_channels")), N_FEATURES) > N_FEATURES:
            x = np.concatenate([x, cues(self, pose, hand, objects)], axis=1)
        return predict(net, x)

    def detect(self, pose, hand="right", objects=None):
        if not pose["smooth"]:
            return []
        b, fps = self.body(pose, hand, objects), pose["fps"]
        prob = self.prob(self.load(), pose, hand, objects)
        out, last = [], len(b.pts) - 1
        for a, e, kind in runs(prob, self.params.threshold, max(1, round(self.params.min_run_s * FPS))):
            fa, fe = min(round(a * fps / FPS), last), min(round((e - 1) * fps / FPS), last)
            v = b.v[fa:fe + 1]
            c = fa + (int(np.nanargmax(v)) if np.isfinite(v).any() else (fe - fa) // 2)  # the wrist-speed peak in the run
            t, source = self.contact(b, c)
            out.append({"type": kind, "start_s": round(fa / fps, 3), "contact_s": round(float(t) / fps, 3),
                        "end_s": round(fe / fps, 3), "score": round(float(1 - prob[a:e, 0].mean()), 2), "contact_from": source})
        return out


@register("strokes.spotter", "hybrid")
class HybridStrokeSpotter(LearnedStrokeSpotter):
    """Fusion's strokes (start, contact, end), each typed by the net (TLD-0033): fusion finds strokes better, the net
    names them better. Without weights, fusion's types; type_from says which."""

    def detect(self, pose, hand="right", objects=None):
        strokes = FusionStrokeSpotter.detect(self, pose, hand, objects)
        try:
            net = self.load()
        except (ValueError, FileNotFoundError):  # no model trained yet: the strokes step still works
            return [{**s, "type_from": "rules"} for s in strokes]
        prob = self.prob(net, pose, hand, objects) if strokes else None
        for s in strokes:
            a = min(round(s["start_s"] * FPS), len(prob) - 1)
            e = max(min(round(s["end_s"] * FPS) + 1, len(prob)), a + 1)
            s["type"], s["type_from"] = CLASSES[1 + int(np.argmax(prob[a:e, 1:].mean(axis=0)))], "net"
        return strokes
