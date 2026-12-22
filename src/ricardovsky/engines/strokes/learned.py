"""The learned stroke spotter (TLD-0031): a small temporal convolution net reads the near player's pose and labels every
frame none or a stroke type; each run of stroke frames is a stroke. The contact inside it is fusion's (the ball's turn
at the racket, else the wrist-speed peak, TLD-0016), so the net says what and when, the ball says the exact frame.
features() and runs() are numpy; the net is torch, imported when it runs (the catalog stays cheap for the app)."""
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ricardovsky.engines.strokes import decoding, kinematics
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


def features(pose, hand, robust=False):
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
    if robust:
        cuts = np.searchsorted(resample(n, pose["fps"]), pose.get("id_switches", []))
        x, quality = kinematics.normalize(p, cuts)
        encoded = encode(x)
        encoded.reshape(len(x), 17, 5)[cuts[cuts < len(x)], :, 3:] = 0
        return np.column_stack([encoded, quality]).astype(np.float32)
    hips, shoulders = p[:, [L_HIP, R_HIP]].mean(axis=1), p[:, [L_SH, R_SH]].mean(axis=1)
    torso = np.linalg.norm(shoulders - hips, axis=1)
    ref = np.nanmedian(torso) if np.isfinite(torso).any() else 1.0
    torso = np.where(torso > 1, torso, ref)  # an unseen torso: the video's usual one
    x = (p - hips[:, None]) / torso[:, None, None]  # NaN everywhere when the hips are unseen: nothing to centre on
    return encode(x)


def encode(x):
    seen = np.isfinite(x[..., 0])
    x = np.where(seen[..., None], x, 0.0)
    d = np.diff(x, axis=0, prepend=x[:1]) * (seen & np.roll(seen, 1, axis=0))[..., None]
    return np.concatenate([x, seen[..., None], d], axis=2).reshape(len(x), N_FEATURES).astype(np.float32)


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


def inputs(spotter, pose, hand, objects, options):
    cuts = sorted(set(pose.get("id_switches", [])) | set((objects or {}).get("cuts", [])))
    x = features({**pose, "id_switches": cuts}, hand, options.get("robust"))
    if not len(x):
        return np.empty((0, kinematics.channels(options)), dtype=np.float32)
    if options.get("fusion_params"):
        spotter = FusionStrokeSpotter(FusionParams(**options["fusion_params"]))
    front = kinematics.facing(x) if options.get("turn") else np.zeros(len(x), bool)
    if front.any():
        x = kinematics.turn(x, front)
    parts = [x]
    if options.get("view"):
        parts.append(kinematics.view(x, pose.get("viewpoint") or pose.get("camera")))
    if options.get("racket"):
        body = spotter.body(pose, hand, objects)
        parts.append(kinematics.turn(kinematics.trajectory(body, resample(len(body.v), body.fps)), front))
    if options.get("cues"):
        parts.append(cues(spotter, pose, hand, objects))
    if options.get("bio"):
        parts.append(kinematics.biomechanics(x))
    return np.column_stack(parts).astype(np.float32)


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


def network(width=64, inputs=N_FEATURES, options=None):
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

    from ricardovsky.engines.strokes.temporal import Graph, Heads, MultiScale

    opts = options or {}
    stem = Graph(inputs, width) if opts.get("graph") else nn.Conv1d(inputs, width, 1)
    blocks = [MultiScale(width, d) if opts.get("multiscale") else Block(d) for d in DILATIONS]
    head = Heads(width, len(CLASSES)) if opts.get("multitask") else nn.Conv1d(width, len(CLASSES), 1)
    net = nn.Sequential(stem, *blocks, nn.Dropout(0.2), head)
    net.options = opts
    return net


def probabilities(net, x):
    import torch

    from ricardovsky.engines.strokes.temporal import logits

    opts = getattr(net, "options", {})
    net.eval()
    with torch.no_grad():
        raw = net(torch.from_numpy(x).T[None])
        scores = logits(raw, opts.get("multitask")) / opts.get("temperature", 1.)
        contact = raw[0, -1].sigmoid().numpy() if opts.get("timed") else None
        return scores.softmax(1)[0].T.numpy(), contact


def predict(net, x):
    return probabilities(net, x)[0]


@dataclass(frozen=True)
class LearnedParams(FusionParams):
    decode_v2: bool = False
    candidate_fusion: bool = False  # hybrid only
    weights: str = ""  # the net's file; empty: strokes-tcn.pt in the data folder's models/, where make promote-model installs it
    threshold: float = 0.5  # a frame is part of a stroke when P(none) is below this
    min_run_s: float = 0.5  # a shorter run is noise, not a stroke
    core_contact: bool = True  # contact without a ball: wrist speed weighed by the net's confidence and the run's middle; off: speed alone


@register("strokes.spotter", "learned")
class LearnedStrokeSpotter(FusionStrokeSpotter):
    """The net's runs for what and when; fusion's contact inside each run (the ball's turn, else the wrist-speed peak).
    Falls back to fusion without weights."""

    Params = LearnedParams
    models = None  # the data folder's models/: the composition root (app.py) sets it, engines don't know data/

    def __init__(self, params=None, net=None):
        super().__init__(params)
        self.net = net  # loaded from params.weights on the first detect when None

    def load(self):
        if self.net is None:
            path = self.params.weights or (self.models / FILE if self.models else None)
            if path is None:
                raise ValueError("learned spotter: no weights ([strokes] weights, or the app's models folder)")
            if not Path(path).is_file():
                raise FileNotFoundError(f"{path} (make train-strokes, then make promote-model)")
            import torch

            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.net = network(saved["width"], saved.get("inputs", N_FEATURES), saved.get("record", {}).get("options"))
            self.net.load_state_dict(saved["state"])
        return self.net

    def infer(self, net, pose, hand, objects):
        options = getattr(net, "options", {})
        if not options and next((m.in_channels for m in net.modules() if hasattr(m, "in_channels")), N_FEATURES) > N_FEATURES:
            options = {"cues": True}
        x = inputs(self, pose, hand, objects, options)
        return probabilities(net, x) if len(x) else (np.empty((0, len(CLASSES))), None)

    def prob(self, net, pose, hand, objects=None):
        return self.infer(net, pose, hand, objects)[0]

    def detect(self, pose, hand="right", objects=None):
        if not pose["smooth"]:
            return []
        try:
            net = self.load()
        except (ValueError, FileNotFoundError) as e:  # no model trained yet: the strokes step still works
            warnings.warn(f"no stroke model, using the rules: {e}", stacklevel=2)
            return [{**s, "type_from": "rules"} for s in FusionStrokeSpotter.detect(self, pose, hand, objects)]
        return self.proposals(self.body(pose, hand, objects), *self.infer(net, pose, hand, objects))

    def intervals(self, b, prob):
        minimum = max(1, round(self.params.min_run_s * FPS))
        if not self.params.decode_v2:
            yield from runs(prob, self.params.threshold, minimum)
            return
        cuts = np.searchsorted(resample(len(b.v), b.fps), b.cuts)
        for a, e in decoding.decode(prob, cuts, self.params.threshold, minimum, max(1, round(self.params.min_gap_s * FPS))):
            yield a, e, decoding.classify(prob, a, e, CLASSES)[0]

    def proposals(self, b, prob, contact):
        out, last, fps = [], len(b.pts) - 1, b.fps
        for a, e, kind in self.intervals(b, prob):
            fa, fe = min(round(a * fps / FPS), last), min(round((e - 1) * fps / FPS), last)
            v = b.v[fa:fe + 1]
            if self.params.core_contact:  # speed alone picks the recovery or the next stroke's take-back at a run's edge
                sure = np.interp(np.arange(fa, fe + 1) * FPS / fps, np.arange(a, e), 1 - prob[a:e, 0])
                v = v * sure * (1 - .75 * np.linspace(-1, 1, len(v)) ** 2)
            c = fa + (int(np.nanargmax(v)) if np.isfinite(v).any() else (fe - fa) // 2)
            t, source = self.contact(b, c)
            if source != "ball" and contact is not None and contact[a:e].max() >= .5:
                t, source = min(fe, round((a + int(contact[a:e].argmax())) * fps / FPS)), "net"
            if (self.params.decode_v2 or self.params.core_contact) and not fa <= t <= fe:
                t, source = c, "wrist"
            score = prob[a:e, CLASSES.index(kind)].mean()  # a stroke and of this type, not only a stroke (docs/results.md)
            out.append({"type": kind, "start_s": round(fa / fps, 3), "contact_s": round(float(t) / fps, 3),
                        "end_s": round(fe / fps, 3), "score": round(float(score), 2), "contact_from": source})
            if source == "ball" and c in b.uncertainty:
                out[-1]["contact_spread_s"] = b.uncertainty[c]
        return out


@register("strokes.spotter", "hybrid")
class HybridStrokeSpotter(LearnedStrokeSpotter):
    """Classify rule proposals, optionally merging learned proposals. Fall back to rules without weights."""

    def detect(self, pose, hand="right", objects=None):
        strokes = FusionStrokeSpotter.detect(self, pose, hand, objects)
        try:
            net = self.load()
        except (ValueError, FileNotFoundError):  # no model trained yet: the strokes step still works
            return [{**s, "type_from": "rules"} for s in strokes]
        if self.params.candidate_fusion and pose["smooth"]:
            body = self.body(pose, hand, objects)
            prob, contact = self.infer(net, pose, hand, objects)
            proposed = self.proposals(body, prob, contact)
            return decoding.reconcile(strokes, proposed, prob, body, FPS, CLASSES,
                                      self.params.min_gap_s, [c / body.fps for c in body.cuts])
        prob = self.prob(net, pose, hand, objects) if strokes else None
        if strokes and not len(prob):
            return [{**s, "type_from": "rules"} for s in strokes]
        for s in strokes:
            a = min(round(s["start_s"] * FPS), len(prob) - 1)
            e = max(min(round(s["end_s"] * FPS) + 1, len(prob)), a + 1)
            s["type"], s["type_from"] = CLASSES[1 + int(np.argmax(prob[a:e, 1:].mean(axis=0)))], "net"
        return strokes
