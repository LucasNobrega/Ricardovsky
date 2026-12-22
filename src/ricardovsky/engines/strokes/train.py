"""Training the learned stroke spotter (TLD-0031): each labelled video's pose as features, its strokes as a class per
frame, the net trained on random crops of the training videos and scored per frame on the held-out ones. Split by
video, never by frame (neighbouring frames are near-copies). torch, numpy."""
import math
import random

import numpy as np

from ricardovsky.engines.strokes import kinematics, supervision
from ricardovsky.engines.strokes.learned import (
    CLASSES,
    DILATIONS,
    FPS,
    N_FEATURES,
    features,
    network,
    predict,
    targets,
)

PAD_S = 2.0  # a video is trained from its first label's start to its last label's end, this much either side: outside
# the stretch the owner labelled, a stroke may simply not be labelled yet, and must not be taught as none
CROP = 256  # frames per training crop (~10 s at 25 fps)
SPEED = 8.0  # each crop played up to this many times slower or faster (#69): a slow-motion stroke is the same stroke
SPEED_P = 0.5  # the share of crops played at another speed; the rest as filmed


def visible(x, y):
    """Ignore stroke frames with nobody tracked: they would teach the net that an empty picture is a stroke."""
    seen = x[:, :N_FEATURES].reshape(-1, 17, 5)[..., 2].any(axis=1)
    y[~seen & (y > 0)] = -100
    return y


def example(pose, hand, labels, extra=None, *, encoded=None):
    """(features, targets) at 25 fps over the labelled stretch of one video; None without labels or pose. extra:
    (frames, k) more channels after the pose's (the rules' cues)."""
    if not labels or not pose["smooth"]:
        return None
    x = encoded if encoded is not None else features(pose, hand)
    if extra is not None:
        x = np.concatenate([x, extra], axis=1)
    y = visible(x, targets(labels, len(x)))
    a = max(round((min(s["start_s"] for s in labels) - PAD_S) * FPS), 0)
    e = min(round((max(s["end_s"] for s in labels) + PAD_S) * FPS), len(x))
    return (x[a:e], y[a:e]) if e - a > 2 * len(DILATIONS) and (y[a:e] >= 0).any() else None


def reviewed_examples(pose, hand, labels, intervals, extra=None, *, encoded=None, multitask=False):
    """Independent sequences prevent sampling unreviewed gaps as negatives. An empty label list is valid."""
    if not pose["smooth"]:
        return []
    x = encoded if encoded is not None else features(pose, hand)
    if extra is not None:
        x = np.concatenate([x, extra], axis=1)
    y = visible(x, targets(labels, len(x)))
    if multitask:
        y = np.column_stack([y, supervision.contacts(labels, len(x))])
    out = []
    for start, end in intervals:
        a, b = math.ceil(start * FPS), math.ceil(end * FPS)
        if b > len(x) + 1 or not np.any(supervision.classes(y[a:b]) >= 0):
            raise ValueError(f"reviewed interval {start}–{end} has missing pose coverage or no scorable frames")
        out.append((x[a:b], y[a:b]))
    return out


def stretch(x, y, k, options=None):
    """The crop as if played k times slower (k < 1: faster): the joints' positions and seen flags between frames, the
    motion taken again from them (it shrinks k times), the targets from the nearest frame. Cues after the pose: the
    peaks between frames, the wrist speed (the last) k times slower."""
    n, m = len(x), max(round(len(x) * k), 2)
    if x.shape[1] > N_FEATURES:
        xp, yk = stretch(x[:, :N_FEATURES], y, k)
        t = np.linspace(0, n - 1, m)
        c = np.stack([np.interp(t, np.arange(n), x[:, j]) for j in range(N_FEATURES, x.shape[1])], 1)
        out = np.concatenate([xp, c], 1).astype(np.float32)
        resize_motion(out, k, options or {})
        return out, yk
    t = np.linspace(0, n - 1, m)
    i0 = np.floor(t).astype(int)
    i1, w = np.minimum(i0 + 1, n - 1), (t - i0)[:, None, None]
    f = x.reshape(n, 17, 5)
    seen = f[i0, :, 2] * f[i1, :, 2]  # seen on both sides, else unseen
    pos = (f[i0, :, :2] * (1 - w) + f[i1, :, :2] * w) * seen[..., None]
    d = np.diff(pos, axis=0, prepend=pos[:1]) * (seen * np.roll(seen, 1, axis=0))[..., None]
    return np.concatenate([pos, seen[..., None], d], 2).reshape(m, -1).astype(np.float32), y[np.round(t).astype(int)]


def resize_motion(x, k, options):
    widths = kinematics.WIDTHS
    i = N_FEATURES + widths["robust"] * bool(options.get("robust"))
    if options.get("view"):
        x[:, i:i+3] = kinematics.view(x, None)[:, :3]
        i += widths["view"]
    if options.get("racket"):
        x[:, i+3:i+5] /= k
        i += widths["racket"]
    if options.get("cues") or not options:
        x[:, i+2] /= k
    if options.get("bio"):
        x[:, -widths["bio"]:] = kinematics.biomechanics(x)


def class_weights(ys):
    """Inverse frequency, so the rare slices count (none is most frames); 0 for a class never seen."""
    counts = np.bincount(np.concatenate([y[y >= 0] for y in ys]), minlength=len(CLASSES)).astype(float)
    w = np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / (counts > 0).sum(), 0.0)
    return np.minimum(w, 50.0).astype(np.float32)  # capped: a class seen a handful of times would swamp the loss


def train(examples, steps=3000, width=64, batch=16, lr=2e-3, seed=0, log=None, speed=SPEED, options=None):
    """The net trained on [(features, targets)]: Adam over random crops, each played at a random speed between 1/speed
    and speed times (log-uniform; SPEED_P of them, speed 1: off), the loss weighted per class and blind to the ignored
    edges. Returns the net."""
    import torch

    torch.manual_seed(seed)
    rng = random.Random(seed)
    options = options or {}
    net = network(width, examples[0][0].shape[1], options)
    if options.get("pretrain"):
        from ricardovsky.engines.strokes.temporal import pretrain

        pretrain(net, examples, options["pretrain"], width, rng, CROP)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights([supervision.classes(y) for _, y in examples])), ignore_index=-100)
    sizes = np.array([len(x) for x, _ in examples], float)
    for step in range(steps):
        xs, ys = crops(examples, sizes, rng, speed, batch, options)
        if not any(np.any(supervision.classes(y) >= 0) for y in ys):  # a crop containing only ignored label edges has undefined loss
            continue
        net.train()
        out = net(torch.from_numpy(np.stack(xs)).transpose(1, 2))
        loss = supervision.objective(out, torch.from_numpy(np.stack(ys)), loss_fn, options.get("hard_negatives"))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log and (step % 500 == 0 or step == steps - 1):
            log(f"step {step}: loss {loss.item():.3f}")
    return net


def crops(examples, sizes, rng, speed, batch, options):
    xs, ys = [], []
    for i in rng.choices(range(len(examples)), weights=sizes, k=batch):  # longer videos give more crops
        x, y = examples[i]
        k = speed ** rng.uniform(-1, 1) if speed > 1 and rng.random() < SPEED_P else 1.0
        span = round(CROP / k)  # the source frames that make CROP frames at that speed
        a = rng.randrange(max(len(x) - span, 0) + 1)
        xc, yc = stretch(x[a:a + span], y[a:a + span], k, options) if k != 1 else (x[a:a + span], y[a:a + span])
        xc, yc = xc[:CROP], yc[:CROP]
        if options.get("augment") and rng.random() < .5:
            xc = kinematics.augment(xc, rng, options)
        pad = CROP - len(xc)
        xs.append(np.pad(xc, ((0, pad), (0, 0))))
        ys.append(np.pad(yc, [(0, pad)] + [(0, 0)] * (yc.ndim - 1), constant_values=-100))
    return xs, ys


def frame_scores(net, examples):
    """Per-frame accuracy over the scored frames, and F1 per class, on [(features, targets)]."""
    conf = np.zeros((len(CLASSES), len(CLASSES)), int)  # (label, predicted)
    for x, y in examples:
        pred = predict(net, x).argmax(axis=1)
        y = supervision.classes(y)
        keep = y >= 0
        np.add.at(conf, (y[keep], pred[keep]), 1)
    f1 = {}
    for k, c in enumerate(CLASSES):
        tp, n_pred, n_true = conf[k, k], conf[:, k].sum(), conf[k].sum()
        if n_true:
            f1[c] = round(float(2 * tp / (n_pred + n_true)), 3)
    return {"accuracy": round(float(np.trace(conf) / max(conf.sum(), 1)), 3), "f1": f1, "frames": int(conf.sum())}


def save(net, path, width, record):
    import torch

    torch.save({"state": net.state_dict(), "width": width, "inputs": net[0].in_channels, "record": record}, path)
