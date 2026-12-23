"""A narrower ball net, taught by today's (TLD-0045), for make train-ball and kaggle/train_ball.py: TrackNetV3 at a
smaller width, on RacketVision's labelled tennis frames plus the heatmaps RacketVision's own net (the teacher) gives
them. Its train split trains, its val split picks the best epoch, its test split is never opened. OpenCV, numpy, torch."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional
from torch.optim.swa_utils import update_bn

from ricardovsky.engines.ball import tracknet_model
from ricardovsky.engines.ball.evaluate import (
    RV,
    answer,
    batches,
    clips,
    fetch,
    inputs,
    labels,
    near,
    score,
)
from ricardovsky.engines.ball.tracknet import SEQ, H, TrackNetV3Detector, W

IMAGES = SEQ + 1  # the background, then the frames
SIGMA = 3.5  # px, the labels' Gaussian: what the teacher was trained on
LAST = "ball-last.pt"  # everything a cut run needs to go on
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEV.type == "cuda" and torch.cuda.get_device_capability()[0] >= 7  # fp16: faster on a T4, slower on a GTX 1060


def prepare(rv, cache, split, teacher, n=None):
    """The labelled frames of a split as pictures in cache/<split>: the net's input (one JPEG, its 5 images on top of
    each other) and the teacher's heatmap of it (PNG). A clip already there is kept. Returns a row per frame."""
    model, dev = tracknet_model.load(teacher)
    folder, rows = Path(cache) / split, []
    folder.mkdir(parents=True, exist_ok=True)
    for clip in clips(rv, split, n):
        done, made = folder / "{}_{}.json".format(*clip), []
        if not done.is_file():
            truth = labels(rv, clip)
            for group in batches(inputs(rv, clip, truth, dev)):
                for (f, x), hm in zip(group, tracknet_model.heatmaps(model, [x for _, x in group])):
                    name = f"{done.stem}_{f:05d}"
                    images = (x.cpu().numpy() * 255).round().astype(np.uint8).reshape(IMAGES, 3, H, W)
                    cv2.imwrite(str(folder / f"{name}.jpg"), images.transpose(0, 2, 3, 1).reshape(-1, W, 3),
                                [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
                    cv2.imwrite(str(folder / f"{name}.png"), (hm * 255).round().astype(np.uint8))
                    made.append({"name": name, "ball": truth[f], "teacher": answer(hm)})
            done.with_suffix(".part").write_text(json.dumps(made))
            done.with_suffix(".part").replace(done)
            print(f"{split}: {done.stem}, {len(made)} frames", flush=True)
        rows += json.loads(done.read_text())
    return rows


def label_map(ball):
    """The heatmap a label asks for: a Gaussian on the ball, nothing when it is not visible."""
    if ball is None:
        return np.zeros((H, W), np.float32)
    gx, gy = (np.exp(-(np.arange(n) - c) ** 2 / (2 * SIGMA ** 2)) for n, c in ((W, ball[0]), (H, ball[1])))
    return np.outer(gy, gx).astype(np.float32)


def augment(images, maps, ball, rng):
    """One random change for the 5 images and the heatmaps alike, never hiding the ball: mirrored half the time, zoomed
    in up to 1.25 times with the ball inside, darker or a little brighter, each colour a little apart."""
    x, y = ball or (rng.uniform(0, W), rng.uniform(0, H))
    if rng.random() < 0.5:
        images, maps, x = [cv2.flip(p, 1) for p in images], [cv2.flip(m, 1) for m in maps], W - 1 - x
    keep, pad = rng.uniform(0.8, 1), 8  # the share of the picture kept, each way; px around the ball
    x0, y0 = (float(np.clip(rng.uniform(c + pad - keep * n, c - pad), 0, n - keep * n)) for c, n in ((x, W), (y, H)))
    zoom = np.array([[1, 0, -x0], [0, 1, -y0]]) / keep
    gains = rng.uniform(0.6, 1.1) * rng.uniform(0.9, 1.1, 3)
    lut = np.clip(np.arange(256)[:, None] * gains, 0, 255).astype(np.uint8)[None]
    return [cv2.LUT(cv2.warpAffine(p, zoom, (W, H)), lut) for p in images], [cv2.warpAffine(m, zoom, (W, H)) for m in maps]


class Pictures(torch.utils.data.Dataset):
    """(input as bytes, [the label's heatmap, the teacher's], whether the teacher agrees with the label) per row."""

    def __init__(self, folder, rows, change):
        self.folder, self.rows, self.change = Path(folder), rows, change

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        r = self.rows[k]
        images = list(cv2.imread(str(self.folder / f"{r['name']}.jpg")).reshape(IMAGES, H, W, 3))
        maps = [label_map(r["ball"]), cv2.imread(str(self.folder / f"{r['name']}.png"), 0).astype(np.float32) / 255]
        if self.change:
            images, maps = augment(images, maps, r["ball"], np.random.default_rng(int(torch.randint(2 ** 31, ()))))
        agrees = near(r["ball"], r["teacher"]) or r["ball"] is r["teacher"] is None
        return torch.from_numpy(np.stack(images).transpose(0, 3, 1, 2).reshape(-1, H, W)), torch.from_numpy(np.stack(maps)), float(agrees)


def loss(logits, want):
    """Per picture, cross-entropy weighted by the squared error: the empty background, 99.9 % of the pixels, soon counts
    for nothing, and the lowest point is exactly want, hard or soft."""
    each = functional.binary_cross_entropy_with_logits(logits, want, reduction="none")
    return ((logits.sigmoid() - want) ** 2 * each).flatten(1).sum(1)


def validate(net, plain, loader, rows):
    """The score on validation. First the batch norms' averages are taken again over plain training pictures: those of the
    changed ones (darker, zoomed in) can keep a net that finds the ball from passing the threshold."""
    update_bn((x.to(DEV).float() / 255 for x, _, _ in plain), net)
    net.eval()
    got = []
    with torch.no_grad(), torch.autocast(DEV.type, torch.float16, enabled=AMP):
        for x, _, _ in loader:
            got += [answer(hm) for hm in net(x.to(DEV).float() / 255).float().cpu().numpy()]
    net.train()
    return score([(a, r["ball"]) for a, r in zip(got, rows)])


def slim(net, teacher):
    """The net started from the teacher's own channels (a state dict): in each layer those its batch norm lets through
    most, in the last one a quarter that say "ball" and the rest that say "not the ball" (few say "ball", and without them
    no answer can pass the threshold). From random weights a narrow net takes far longer to see the ball at all (TLD-0045)."""
    state, (_, d, _, _) = net.state_dict(), teacher["predictor.weight"].shape
    n = state["predictor.weight"].shape[1]
    if n > d:
        raise SystemExit(f"--width: at most {d}, the teacher's")
    ball = teacher["predictor.weight"][-1, :, 0, 0].argsort()  # the last layer's channels, from "not the ball" to "ball"
    ends = torch.cat([ball[:n - max(1, n // 4)], ball[-max(1, n // 4):]])

    def block(name, into):  # into: the channels kept of what the block reads; returns those kept of what it writes
        for conv, _ in getattr(net, name).named_children():
            at = f"{name}.{conv}"
            keep = teacher[f"{at}.bn.weight"].abs().topk(len(state[f"{at}.bn.weight"])).indices
            keep = (ends if at == "up_block_3.conv_2" else keep).sort().values
            state[f"{at}.conv.weight"] = teacher[f"{at}.conv.weight"][keep][:, into]
            for part in ("weight", "bias", "running_mean", "running_var"):
                state[f"{at}.bn.{part}"] = teacher[f"{at}.bn.{part}"][keep]
            into = keep
        return into

    one = block("down_block_1", torch.arange(3 * IMAGES, device=DEV))
    two = block("down_block_2", one)
    three = block("down_block_3", two)
    up = block("up_block_1", torch.cat([block("bottleneck", three), 8 * d + three]))  # as forward joins them
    up = block("up_block_2", torch.cat([up, 4 * d + two]))
    up = block("up_block_3", torch.cat([up, 2 * d + one]))
    state["predictor.weight"], state["predictor.bias"] = teacher["predictor.weight"][:, up], teacher["predictor.bias"]
    net.load_state_dict(state)


class Run:
    """One training run in its folder: the best weights by validation F1, with their record, and LAST to go on from."""

    def __init__(self, out, a, began, teacher):
        self.a, self.out, self.began = a, Path(out), began
        self.net = tracknet_model.TrackNetV3(a.width).to(DEV)
        slim(self.net, torch.load(teacher, map_location=DEV, weights_only=True))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=a.lr)
        self.scaler = torch.amp.GradScaler(DEV.type, enabled=AMP)
        self.before, self.history = 0.0, []  # hours of the runs this one goes on from; a row per epoch
        if (self.out / LAST).is_file():
            self.resume(torch.load(self.out / LAST, map_location=DEV, weights_only=True))

    def resume(self, was):
        if was["width"] != self.a.width:
            raise SystemExit(f"{self.out / LAST} is a run at width {was['width']}: give another --out, or delete it")
        for name in ("net", "opt", "scaler"):
            if was[name]:  # the scaler's is empty after a run in fp32
                getattr(self, name).load_state_dict(was[name])
        self.before, self.history = was["hours"], was["history"]
        print(f"going on after epoch {len(self.history)}, {self.before:.2f} h", flush=True)

    def hours(self):
        return self.before + (time.monotonic() - self.began) / 3600

    def step(self, x, maps, agrees):
        with torch.autocast(DEV.type, torch.float16, enabled=AMP):
            logits = self.net.logits(x.to(DEV).float() / 255)[:, -1]
        maps = maps.to(DEV)
        label, teacher = loss(logits.float(), maps[:, 0]), loss(logits.float(), maps[:, 1]) * agrees.to(DEV).float()
        self.opt.zero_grad()
        self.scaler.scale((label + self.a.teacher_weight * teacher).mean()).backward()
        self.scaler.step(self.opt)
        self.scaler.update()
        return torch.stack([label.mean(), teacher.mean()]).detach()

    def epoch(self, loader):
        """One pass, the learning rate on a cosine from lr to 0 at the last epoch or the last hour, whichever is first."""
        torch.manual_seed(len(self.history))
        total, steps = torch.zeros(2, device=DEV), 0
        for batch in loader:
            part = max((len(self.history) + steps / len(loader)) / self.a.epochs, self.hours() / self.a.hours)
            if part >= 1:
                break
            for g in self.opt.param_groups:
                g["lr"] = self.a.lr * (1 + math.cos(math.pi * part)) / 2
            total, steps = total + self.step(*batch), steps + 1
        return (total / max(steps, 1)).tolist()

    def save(self, losses, val, record):
        best = max((h["f1"] for h in self.history), default=-1)
        self.history.append({**val, "loss_labels": losses[0], "loss_teacher": losses[1], "hours": round(self.hours(), 3)})
        if val["f1"] > best:
            path = self.out / f"ball-tracknet-d{self.a.width}.pt"
            put({k: v.cpu() for k, v in self.net.state_dict().items()}, path)
            record = {**record, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "epoch": len(self.history),
                      "validation": val, "history": self.history}
            path.with_suffix(".json").write_text(json.dumps(record, indent=1))
        put({"width": self.a.width, "hours": self.hours(), "history": self.history, "net": self.net.state_dict(),
             "opt": self.opt.state_dict(), "scaler": self.scaler.state_dict()}, self.out / LAST)


def put(state, path):
    """torch.save that a cut cannot leave half written."""
    torch.save(state, path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)


def train(a):
    """a: arguments(). Returns the run's history, a row per epoch."""
    began, out = time.monotonic(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fetch(a.rv, ("train", "val"), a.clips)
    teacher = Path(a.teacher) if a.teacher else TrackNetV3Detector().weights(Path(a.models))
    rows = {split: prepare(a.rv, a.cache, split, teacher, a.clips) for split in ("train", "val")}
    torch.cuda.empty_cache()  # the teacher is done
    reference = score([(r["teacher"], r["ball"]) for r in rows["val"]])
    print(f"{len(rows['train'])} frames to train on; the teacher on the {len(rows['val'])} of validation: F1 {reference['f1']:.3f}", flush=True)
    batch, options = a.batch or (16 if AMP else 8), {"num_workers": a.workers, "pin_memory": DEV.type == "cuda"}
    loaders = {split: torch.utils.data.DataLoader(Pictures(Path(a.cache) / split, r, split == "train"), batch,
                                                  shuffle=split == "train", drop_last=split == "train", **options)
               for split, r in rows.items()}
    plain = torch.utils.data.DataLoader(Pictures(Path(a.cache) / "train", rows["train"][::max(1, len(rows["train"]) // 256)], False), batch, **options)
    record = {"width": a.width, "settings": {**vars(a), "batch": batch}, "teacher_sha256": hashlib.sha256(teacher.read_bytes()).hexdigest(),
              "teacher_validation": reference}
    run = Run(out, a, began, teacher)
    while len(run.history) < a.epochs and run.hours() < a.hours:
        losses = run.epoch(loaders["train"])
        val = validate(run.net, plain, loaders["val"], rows["val"])
        run.save(losses, val, record)
        print(f"epoch {len(run.history)}/{a.epochs}: loss {losses[0]:.2f} on labels, {losses[1]:.2f} on the teacher; validation F1 "
              f"{val['f1']:.3f}, precision {val['precision']:.3f}, recall {val['recall']:.3f}; {run.hours():.2f} h", flush=True)
    if not run.history:
        raise SystemExit(f"nothing trained: the preparation took the whole {a.hours} h")
    print(f"best: {out / f'ball-tracknet-d{a.width}.pt'}, F1 {max(h['f1'] for h in run.history):.3f}", flush=True)
    return run.history


def arguments(args=None, rv=RV, cache="data/datasets/ball-pictures", models="data/models"):
    p = argparse.ArgumentParser(prog="train-ball", description="Train a narrower ball net with today's as teacher (TLD-0045)")
    p.add_argument("--width", type=int, default=32, help="the net's d (the teacher's: 64)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--hours", type=float, default=8.0, help="stop after this long, the preparation and earlier runs in --out included")
    p.add_argument("--batch", type=int, help="default: 16 in fp16 (T4), 8 in fp32 (GTX 1060)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--teacher-weight", type=float, default=1.0, help="the teacher's loss against the labels'; 0: labels only")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="processes reading pictures")
    p.add_argument("--clips", type=int, help="only the first N clips of each split, to try it out")
    p.add_argument("--teacher", help="the teacher's weights (default: RacketVision's, fetched); another teacher needs another --cache")
    p.add_argument("--rv", default=rv, help=f"RacketVision's tennis/ dir, filled if missing (default: {rv})")
    p.add_argument("--cache", default=cache, help=f"the prepared pictures (default: {cache})")
    p.add_argument("--models", default=models, help=f"the weights' folder (default: {models})")
    p.add_argument("--out", help="this run's folder; the same one again goes on after a cut (default: ball-runs/ in --models)")
    a = p.parse_args(args)
    a.out = a.out or str(Path(a.models) / "ball-runs")
    return a


if __name__ == "__main__":
    train(arguments())
