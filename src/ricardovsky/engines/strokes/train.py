"""Training the learned stroke spotter (TLD-0031): each labelled video's pose as features, its strokes as a class per
frame, the net trained on random crops of the training videos and scored per frame on the held-out ones. Split by
video, never by frame (neighbouring frames are near-copies). torch, numpy."""
import random

import numpy as np

from ricardovsky.engines.strokes.learned import (
    CLASSES,
    DILATIONS,
    FPS,
    features,
    network,
    predict,
    targets,
)

PAD_S = 2.0  # a video is trained from its first label's start to its last label's end, this much either side: outside
# the stretch the owner labelled, a stroke may simply not be labelled yet, and must not be taught as none
CROP = 256  # frames per training crop (~10 s at 25 fps)


def example(pose, hand, labels):
    """(features, targets) at 25 fps over the labelled stretch of one video; None without labels or pose."""
    if not labels or not pose["smooth"]:
        return None
    x = features(pose, hand)
    y = targets(labels, len(x))
    a = max(round((min(s["start_s"] for s in labels) - PAD_S) * FPS), 0)
    e = min(round((max(s["end_s"] for s in labels) + PAD_S) * FPS), len(x))
    return (x[a:e], y[a:e]) if e - a > 2 * len(DILATIONS) else None


def class_weights(ys):
    """Inverse frequency, so the rare slices count (none is most frames); 0 for a class never seen."""
    counts = np.bincount(np.concatenate([y[y >= 0] for y in ys]), minlength=len(CLASSES)).astype(float)
    w = np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / (counts > 0).sum(), 0.0)
    return np.minimum(w, 50.0).astype(np.float32)  # capped: a class seen a handful of times would swamp the loss


def train(examples, steps=3000, width=64, batch=16, lr=2e-3, seed=0, log=None):
    """The net trained on [(features, targets)]: Adam over random crops, the loss weighted per class and blind to the
    ignored edges. Returns the net."""
    import torch

    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = network(width)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights([y for _, y in examples])), ignore_index=-100)
    sizes = np.array([len(x) for x, _ in examples], float)
    for step in range(steps):
        xs, ys = [], []
        for i in rng.choices(range(len(examples)), weights=sizes, k=batch):  # longer videos give more crops
            x, y = examples[i]
            a = rng.randrange(max(len(x) - CROP, 0) + 1)
            xc, yc = x[a:a + CROP], y[a:a + CROP]
            pad = CROP - len(xc)
            xs.append(np.pad(xc, ((0, pad), (0, 0))))
            ys.append(np.pad(yc, (0, pad), constant_values=-100))
        net.train()
        out = net(torch.from_numpy(np.stack(xs)).transpose(1, 2))
        loss = loss_fn(out, torch.from_numpy(np.stack(ys)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log and (step % 500 == 0 or step == steps - 1):
            log(f"step {step}: loss {loss.item():.3f}")
    return net


def frame_scores(net, examples):
    """Per-frame accuracy over the scored frames, and F1 per class, on [(features, targets)]."""
    conf = np.zeros((len(CLASSES), len(CLASSES)), int)  # (label, predicted)
    for x, y in examples:
        pred = predict(net, x).argmax(axis=1)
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

    torch.save({"state": net.state_dict(), "width": width, "record": record}, path)
