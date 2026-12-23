"""The worker's command line (TLD-0007, 0010, 0011, 0013).

usage: make worker   (python -m ricardovsky.worker [--model yolo26m-pose.pt]; [paths] in ricardovsky.toml like the app)
       Engine settings: [pose], [court], [ball], [racket], [strokes] in ricardovsky.toml (TLD-0008, TLD-0015), read once
       at start; a bad name or value stops the worker.
       make pose     (python -m ricardovsky.worker pose VIDEO [-o OUT] [--render MP4] [--model ...]: one run, no DB, no queue)
       make eval-strokes (python -m ricardovsky.worker eval-strokes [-o REPORT.md] [--spotter rules|fusion]: stroke spotting vs the labels, DB read-only)
       make dataset-racket (python -m ricardovsky.worker dataset-racket: our racket labels as a dataset, TLD-0027)
       make train-racket (python -m ricardovsky.worker train-racket: racket keypoints fine-tuned on RacketVision, TLD-0011)
       make kaggle-train, make kaggle-status (python -m ricardovsky.worker kaggle-train [--resume]: the same on a Kaggle GPU, TLD-0044)
       make train-ball, make eval-ball (python -m ricardovsky.worker train-ball [--width 32]: a narrower ball net, TLD-0045)
       make train-strokes (python -m ricardovsky.worker train-strokes [--test VIDEO]: the learned stroke spotter, TLD-0031)
       make experiments / compare-experiments / promote-model / rollback-model (stroke experiments, TLD-0036)
       make eval-racket (python -m ricardovsky.worker eval-racket [-o REPORT.md] [--tracker held|interp|none] [--wide N]:
                     racket tracking vs RacketVision's test labels, TLD-0028; the first run caches detections, GPU)
       make deploy   (python -m ricardovsky.worker service: installs and restarts the worker as a systemd user service, TLD-0013)
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from ricardovsky.app import App
from ricardovsky.domain.splits import LINKS
from ricardovsky.storage.data_dir import DataDir
from ricardovsky.storage.experiments import digest
from ricardovsky.worker import kaggle, splits
from ricardovsky.worker.worker import SERVICE, Worker

CTX = App.get()
DATA = CTX.data
COMMANDS = {}  # name -> fn(args), the one-off commands


def command(name):
    def add(fn):
        COMMANDS[name] = fn
        return fn
    return add


@command("pose")
def pose_once(args):
    """python -m ricardovsky.worker pose VIDEO: the same engine run as a pose job, on any file, writing -o; no DB (make pose)."""
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker pose", description="Track the near player's body: contract v1 JSON.")
    p.add_argument("video")
    p.add_argument("-o", "--out", default="out.json", help="keypoints JSON path")
    p.add_argument("--render", metavar="MP4", help="also write a video with the skeleton burned in")
    p.add_argument("--model", help="pose weights (default: [pose] model)")
    p.add_argument("--conf", type=float, help="min keypoint confidence to trust (default: [pose] conf)")
    p.add_argument("--max-gap", type=float, dest="max_gap_s", help="longest gap to fill, seconds")
    p.add_argument("--window", type=float, dest="window_s", help="smoothing window, seconds")
    p.add_argument("--max-fps", type=float, dest="max_fps", help="pose on every k-th frame above this rate, 0: every frame")
    a = p.parse_args(args)
    flags = {k: getattr(a, k) for k in ("model", "conf", "max_gap_s", "window_s", "max_fps") if getattr(a, k) is not None}
    pipeline = engines(lambda: CTX.pose(**flags))  # a flag beats the file; PoseParams checks it again
    from ricardovsky.engines.pose import render

    doc, raw, sm, meta_frames = pipeline.run(a.video)
    DATA.write_atomic(Path(a.out), json.dumps(doc))
    if a.render:
        render.render(a.video, a.render, raw, sm, pipeline.params.conf)

    summary(doc, raw, sm, meta_frames, a.out)


def summary(doc, raw, sm, meta_frames, out):
    """What make pose prints: frames, the player's coverage, id switches, per-joint coverage."""
    fps, switches, k = doc["fps"], doc["id_switches"], doc["params"]["stride"]
    print(f"{len(raw)} frames ({meta_frames} in metadata), {fps:.3f} fps, posed 1 in {k}: "
          f"{(~np.isnan(raw[::k, 0, 0])).sum()} of {len(raw[::k])} with the player -> {out}")
    if len(raw) != meta_frames:
        print("WARNING: decoded frame count != metadata; the overlay may drift")
    print(f"id switches: {len(switches)}", switches)
    found = (~np.isnan(sm[:, :, 0])).mean(axis=0)
    print("coverage per joint:", ", ".join(f"{n} {c:.0%}" for n, c in zip(doc["keypoints"], found)))


@command("split-dataset")
def split_dataset(args):
    p = argparse.ArgumentParser(prog="split-dataset", description="Inventory, preview or freeze disjoint recording groups.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--init", action="store_true", help="write an editable private inventory")
    mode.add_argument("--freeze", action="store_true", help="save the checked assignment once")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--by", choices=LINKS, default="player", help="keep players and footage apart, or footage alone (TLD-0046)")
    a = p.parse_args(args)
    try:
        splits.plan(CTX, a)
    except (OSError, ValueError) as e:
        p.error(str(e))


@command("eval-strokes")
def eval_strokes(args):
    """Score the frozen validation partition, or explicitly open the final test with --final.
    Without a split, score all labelled clips as an exploratory diagnostic."""
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker eval-strokes", description=eval_strokes.__doc__)
    p.add_argument("-o", "--out", help="also write the report here (markdown)")
    p.add_argument("--final", action="store_true", help="score final test once model selection is complete")
    p.add_argument("--spotter", help="the spotter to score instead of [strokes] spotter (rules, fusion, learned, hybrid)")
    a = p.parse_args(args)
    from dataclasses import asdict

    from ricardovsky.engines.strokes.evaluate import evaluate

    spotter = engines(lambda: CTX.engines("strokes", **({"spotter": a.spotter} if a.spotter else {})))["spotter"]
    role = "test" if a.final else "validation"
    try:
        plan = splits.load(DATA)
        if a.final and not plan:
            p.error("--final requires a frozen split")
        if plan:
            splits.check_weights(DATA, spotter, plan)
        videos, missing = predictions(spotter, plan, role)
        if plan and missing:
            p.error(f"missing frozen pose files: {missing}")
    except (OSError, ValueError) as e:
        p.error(str(e))
    scope = f"Frozen {role} · {plan['hash']}" if plan else "Exploratory only. No independent split."
    far = sum(v.pop("far") for v in videos)
    report = (f"# Stroke spotting (TLD-0010, TLD-0016): `{type(spotter).__name__}`\n\nParams: `{asdict(spotter.params)}`\n\n"
              f"Strokes with their contact on the far half of the court, dropped as the far player's (TLD-0017): {far}.\n\n"
              f"{scope}\n\n"
              + (f"No pose file, skipped: {', '.join(missing)}\n\n" if missing else "") + evaluate(videos))
    print(report)
    if a.out:
        DATA.write_atomic(Path(a.out), report)


def predictions(spotter, plan=None, role="validation"):
    """[{name, fps, labels, pred, far}] of every labelled video with a pose file (far: far-half strokes dropped, as the
    strokes step drops them), and the labelled ones without one."""
    from ricardovsky.worker.experiments import prediction

    videos, missing = [], []
    with CTX.db.session(read_only=True) as s:  # read-only: labels never change here
        cameras = s.videos.cameras()
        views = s.videos.viewpoints()
        labelled = [({**v, "camera": cameras.get(v["filename"]), "viewpoint": views.get(v["filename"])},
                     s.court.shots_of(v["filename"])) for v in splits.select(s, plan, {role})]
    for v, shots in labelled:
        path = DATA.pose_path(v["filename"])
        if not path.is_file():
            missing.append(v["filename"])
            continue
        pose, objects = json.loads(path.read_text()), DATA.objects_path(v["filename"])
        objects = json.loads(objects.read_text()) if objects.is_file() else None
        videos.append(prediction(spotter, v, pose, objects, shots))
    return videos, missing


@command("check-strokes")
def check_strokes(args):
    """Find where the labels and the stroke detector disagree, for the Review page (TLD-0039). Trains four temporary
    nets on the CPU; each video is read by the one that never saw it. The active model does not change."""
    from ricardovsky.worker import check

    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker check-strokes", description=check_strokes.__doc__)
    p.add_argument("--steps", type=int, default=3000)
    a = p.parse_args(args)
    if a.steps < 1:
        p.error("steps must be positive")
    try:
        check.run(CTX, a.steps)
    except (ValueError, OSError) as e:
        p.error(str(e))


@command("train-strokes")
def train_strokes(args):
    """Save an isolated stroke experiment (TLD-0036). Promote separately with promote-model.
    --test VIDEO holds a video out and scores it per frame, and as strokes: learned, hybrid (TLD-0033) and fusion."""
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker train-strokes", description=train_strokes.__doc__)
    p.add_argument("--test", action="append", default=[], metavar="VIDEO", help="a video filename to hold out (repeat it)")
    p.add_argument("--test-camera", choices=["behind", "court", "side"],
                   help="hold out every video with this camera (Details): a view the model never trained on")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--speed", type=float, default=8.0, help="crops played up to this many times slower or faster (1: off, #69)")
    for flag, help_text in {
        "robust": "interpolate short gaps and fall back to shoulder anchoring",
        "bio": "projected joint angles, reach and motion",
        "view": "body-relative motion and camera metadata",
        "augment": "random joint dropout and camera roll",
        "turn": "a player who faces the camera turned around, as if filmed from behind",
        "racket": "racket head position and motion relative to the wrist",
        "graph": "spatial skeleton graph convolution",
        "multiscale": "parallel temporal receptive fields",
        "multitask": "separate detection, type and timed-contact heads (frozen split)",
        "hard-negatives": "mine reviewed background online (frozen split)",
        "prioritize": "write train-only review candidates (frozen split)",
        "decode-v2": "hysteresis and peak splitting",
        "valid-contacts": "rank physically valid ball contacts",
        "candidate-fusion": "merge independent hybrid proposals",
    }.items():
        p.add_argument("--" + flag, action="store_true", help=help_text)
    p.add_argument("--pretrain", type=int, default=0, metavar="STEPS", help="masked joint reconstruction steps")
    p.add_argument("--calibrate", metavar="VIDEO", help="reserve this frozen train group for temperature scaling")
    p.add_argument("--cues", action="store_true", help="the rules' when as input too (TLD-0033 step 2): retrain after a [strokes] change")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-o", "--out", type=Path, help="also export the run to a new .pt and .json outside managed folders")
    a = p.parse_args(args)
    if a.pretrain < 0:
        p.error("pretrain steps must be nonnegative")
    if a.steps < 1 or not math.isfinite(a.speed) or not 1 <= a.speed <= 256:
        p.error("steps must be positive and speed must be between 1 and 256")
    from ricardovsky.worker import experiments

    try:
        experiments.run(CTX, a)
    except (ValueError, OSError) as e:
        p.error(str(e))


@command("experiments")
def list_experiments(args):
    from ricardovsky.worker.experiments import registry, summary

    p = argparse.ArgumentParser(prog="experiments", description="List stroke runs or inspect one manifest.")
    p.add_argument("run", nargs="?")
    a = p.parse_args(args)
    store = registry(DATA)
    try:
        if a.run:
            print(json.dumps(store.read(a.run), indent=2))
        else:
            print("Default stroke model:", store.active_id())
            print("\n".join(map(summary, store.records())) or "No stroke experiments yet.")
    except (ValueError, OSError) as e:
        p.error(str(e))


@command("compare-experiments")
def compare_experiments(args):
    from ricardovsky.worker.experiments import compare, registry

    p = argparse.ArgumentParser(prog="compare-experiments", description="Compare stroke runs in argument order.")
    p.add_argument("runs", nargs="+")
    a = p.parse_args(args)
    if len(a.runs) < 2:
        p.error("specify at least two run IDs")
    store = registry(DATA)
    try:
        print(compare([store.read(name) for name in a.runs]))
    except (ValueError, OSError) as e:
        p.error(str(e))


@command("promote-model")
def promote_model(args):
    switch_model(args, rollback=False)


@command("rollback-model")
def rollback_model(args):
    switch_model(args, rollback=True)


def switch_model(args, rollback):
    from ricardovsky.worker.experiments import registry

    p = argparse.ArgumentParser(prog="rollback-model" if rollback else "promote-model",
                                description="Switch default stroke weights on disk. A loaded worker keeps its cached net.")
    if not rollback:
        p.add_argument("run")
    a = p.parse_args(args)
    store = registry(DATA)
    try:
        if rollback:
            store.rollback()
        else:
            store.promote(a.run)
    except (ValueError, OSError) as e:
        p.error(str(e))
    print(f"Updated {store.active}. Custom weights paths and already loaded models are unchanged.")


def unit(checkout, python, config=None):
    """The unit file: this checkout's worker in the host .venv, run from the checkout so it reads the same settings
    (and [paths]) as make, restarted after a crash."""
    def q(s):  # one quoted systemd word: "%" is a specifier, backslash and quote are escapes
        return '"' + str(s).replace("%", "%%").replace("\\", "\\\\").replace('"', '\\"') + '"'
    env = ["PYTHONUNBUFFERED=1"] + ([f"RICARDOVSKY_CONFIG={Path(config).resolve()}"] if config else [])
    return "\n".join([
        "# Written by make deploy (python -m ricardovsky.worker service, TLD-0013); rewritten on every deploy.",
        "[Unit]", "Description=Ricardovsky worker",
        "[Service]", f"WorkingDirectory={str(Path(checkout).resolve()).replace('%', '%%')}", *(f"Environment={q(e)}" for e in env),
        f"ExecStart={q(python)} -m ricardovsky.worker", "Restart=on-failure", "RestartSec=5",
        "[Install]", "WantedBy=default.target", ""])


@command("service")
def service(args=()):
    """python -m ricardovsky.worker service: install the unit (if changed) and restart the worker, so new code and settings load."""
    try:
        CTX.settings  # noqa: B018 - a bad setting stops the deploy here; [worker] host can only be "local" until phase 2
    except ValueError as e:
        sys.exit(f"worker: {e}")
    path = Path.home() / ".config/systemd/user" / f"{SERVICE}.service"
    text = unit(Path(__file__).parents[3], sys.executable, os.environ.get("RICARDOVSKY_CONFIG"))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text() != text:
        path.write_text(text)
    for cmd in (["daemon-reload"], ["enable", SERVICE], ["restart", SERVICE]):
        try:
            subprocess.run(["systemctl", "--user", *cmd], check=True)
        except (OSError, subprocess.CalledProcessError) as e:  # no systemd, or no user session (e.g. over plain SSH)
            sys.exit(f"worker: systemctl --user {' '.join(cmd)} failed ({e}); run make worker by hand instead")
    print(f"worker: {SERVICE} restarted on {DATA.root.resolve()} (logs: make worker-logs)")
    linger = subprocess.run(["loginctl", "show-user", os.environ.get("USER", ""), "-p", "Linger", "--value"],
                            check=False, capture_output=True, text=True).stdout.strip()  # no answer: print the hint
    if linger != "yes":
        print("worker: it starts when you log in; to start it at boot like the app, run once: sudo loginctl enable-linger $USER")


def engines(build):
    """build(), or exit naming the bad setting: a wrong name or parameter stops the start (TLD-0008, TLD-0015)."""
    try:
        return build()
    except ValueError as e:
        sys.exit(f"worker: {e}")


def settings():
    """The pose params the worker runs with ([pose] in ricardovsky.toml, checked)."""
    return engines(lambda: CTX.pose()).params


@command("dataset-racket")
def dataset_racket(args):
    """Our racket labels (the Training data page, TLD-0026) as a YOLO pose set in data/datasets/racket-own/, split by
    frozen groups when available, otherwise by video (TLD-0027). Rewritten whole each time."""
    argparse.ArgumentParser(prog="python -m ricardovsky.worker dataset-racket", description=dataset_racket.__doc__).parse_args(args)
    from ricardovsky.engines.racket.train import RacketExport

    if CTX.db.version() < 8:
        sys.exit("the DB has no labels table yet: start the app once (make deploy) so it migrates the DB")
    with CTX.db.session(read_only=True) as s:
        rows = s.labels.done("racket")
    assignment, split_hash = engines(lambda: splits.racket_partition(CTX))
    if assignment is not None:
        if out := {r["filename"] for r in rows} - assignment.keys():
            print("left out, no place in the frozen split:", ", ".join(sorted(out)))
        rows = [r for r in rows if r["filename"] in assignment]
        if not rows:
            sys.exit("no racket annotations in this split")
    exporter = RacketExport(DATA.video_path, CTX.settings.labelling.racket_test, assignment, split_hash)
    m = exporter.write(rows, DATA.root / "datasets" / "racket-own")
    for name, v in m["videos"].items():
        print(f"{v['split']:5} {name}: {v['frames']} frames, {v['objects']} rackets" + (f", {v['missing']} not decoded" if v["missing"] else ""))
    print(f"frames {m['frames']}, rackets {m['objects']} -> {DATA.root / 'datasets' / 'racket-own'}")


@command("kaggle-train")
def kaggle_train(args):
    """Train the racket model on a free Kaggle GPU: export our labels, upload them, start the notebook (TLD-0044)."""
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker kaggle-train", description=kaggle_train.__doc__)
    p.add_argument("--resume", action="store_true", help="start the notebook on the last upload, after a failed start")
    kaggle.train(DATA, lambda: dataset_racket([]), p.parse_args(args).resume)


@command("kaggle-status")
def kaggle_status(args):
    """How the last Kaggle run is going; when it has ended, download and check its weights (TLD-0044)."""
    argparse.ArgumentParser(prog="python -m ricardovsky.worker kaggle-status", description=kaggle_status.__doc__).parse_args(args)
    kaggle.status(DATA)


@command("train-racket")
def train_racket(args):
    """Fine-tune YOLO26-pose on RacketVision's tennis rackets, and on ours when make dataset-racket made them
    (TLD-0027); score the new and the current model on both validation sets, and keep the new one only if it does better."""
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker train-racket", description=train_racket.__doc__)
    p.add_argument("--rv", default=str(DATA.root / "datasets" / "racketvision" / "tennis"),
                   help="RacketVision's tennis/ dir: info/*_coco.json and videos/ (default: data/datasets/racketvision/tennis)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--hours", type=float, default=8.0, help="stop after this long at most (default 8)")
    p.add_argument("--weights", help="skip training: score and maybe promote these weights (trained on Kaggle, kaggle/)")
    a = p.parse_args(args)
    from ricardovsky.engines.racket.train import (
        RacketTrainer,
        better,
        both_yaml,
        promote,
        training,
    )
    from ricardovsky.engines.racket.yolo import YoloRacketDetector

    with CTX.db.session(read_only=True) as s:
        if s.jobs.running():
            sys.exit("a worker job is running: training needs the GPU for hours, start it when the worker is idle")
    t, own = RacketTrainer(a.rv, DATA.root / "datasets" / "racket-yolo"), DATA.root / "datasets" / "racket-own"
    expected = engines(lambda: splits.check_racket_export(CTX, own))
    engines(lambda: splits.check_import(a.weights, own, expected))
    if not (t.out / "data.yaml").is_file():
        t.fetch()
        print("frames:", t.prepare(), flush=True)
    has_own = (own / "manifest.json").is_file()
    data = both_yaml([t.out, own], own.parent / "racket-both.yaml") if has_own else None
    best = Path(a.weights) if a.weights else t.train(epochs=a.epochs, hours=a.hours, project=str(DATA.models / "racket-runs"), data=data)
    validation = {"racketvision": t.out, **({"own": own} if has_own and (own / "images" / "val").is_dir() else {})}

    def scores(weights):
        out = {}
        for name, root in validation.items():
            breakdown = {}
            pck, per, recall, n = t.pck(weights, split="val", root=root, diagnostics=breakdown)
            each = breakdown.pop("recordings", [])
            out[name] = {"breakdown": breakdown, "pck": pck, "per_keypoint": per, "box_recall": recall, "rackets": n,
                         "recordings": len(each), "pck_per_recording": sum(each) / len(each) if each else None}
            print(f"  {name} validation: PCK@0.1 {pck:.3f} {per}, box recall {recall:.3f} over {n} rackets{averaged(each)}", flush=True)
        return out

    current = DATA.models / YoloRacketDetector.FILE
    print("new model:")
    new = scores(best)
    print("current model:")
    cur = scores(current) if current.is_file() else None
    if cur and expected and not from_split(current, expected):
        print("  it did not train with this split, so it may know our validation recordings: RacketVision's validation decides")
        cur.pop("own", None)
    ok, why = better(new, cur, CTX.settings.labelling.min_test_rackets)
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], check=False, capture_output=True, text=True).stdout.strip()
    datasets = [{"name": "racketvision"}] + ([{"name": "racket-own", **{k: v for k, v in json.loads((own / "manifest.json").read_text()).items()
                                                                       if k in ("frames", "objects", "hash", "split_hash")}}] if has_own else [])
    record = {"datasets": datasets, "commit": commit or None, "training": {**training(best), **({"where": "kaggle/train_racket.py"} if a.weights else {})}, "selection_split": "val", "metrics": new, "weights": str(best)}
    validation_record = {"split_hash": expected, "candidate": new, "baseline": cur,
                         "export": datasets[-1].get("hash") if has_own else None}
    DATA.models.mkdir(parents=True, exist_ok=True)
    DataDir.write_atomic(DATA.models / "racket-validation.json", json.dumps(validation_record))
    if ok:
        record["sha256"] = digest(Path(best).read_bytes())
        print(f"promoted ({why}) ->", promote(DATA.models, YoloRacketDetector.FILE, best, record))
    else:
        print(f"kept the current model ({why}); the new weights stay in {best}")


def averaged(each):
    """Frames of one recording look alike: the mean of the recordings' own scores, beside the pooled one."""
    return f"; {sum(each) / len(each):.3f} as the mean of {len(each)} recordings" if each else ""


def from_split(model, expected):
    """Whether these weights are the ones promoted from training with this frozen split."""
    record = model.with_suffix(".json")
    record = json.loads(record.read_text()) if record.is_file() else {}
    return record.get("sha256") == digest(model.read_bytes()) and any(d.get("split_hash") == expected for d in record["datasets"])


@command("final-racket")
def final_racket(args):
    """Score the selected detector on the frozen local test frames, without training or promotion."""
    from ricardovsky.engines.racket.train import RacketTrainer
    from ricardovsky.engines.racket.yolo import YoloRacketDetector

    p = argparse.ArgumentParser(prog="final-racket", description=final_racket.__doc__)
    p.parse_args(args)
    own = DATA.root / "datasets" / "racket-own"
    expected = engines(lambda: splits.check_racket_export(CTX, own))
    if not expected:
        p.error("final scoring needs a frozen local dataset")
    model = DATA.models / YoloRacketDetector.FILE
    if not from_split(model, expected):
        p.error("the promoted model does not belong to this frozen split")
    t = RacketTrainer(DATA.root / "datasets" / "racketvision" / "tennis", DATA.root / "datasets" / "racket-yolo")
    breakdown = {}
    pck, per, recall, n = t.pck(model, split="test", root=own, diagnostics=breakdown)
    if not n:
        p.error("no test rackets to score")
    print(f"Final test {expected}: PCK@0.1 {pck:.3f} {per}, box recall {recall:.3f} over {n} rackets"
          + averaged(breakdown.get("recordings", [])))


@command("benchmark-racket")
def benchmark_racket(args):
    """Replay local development labels against unmasked tracks and single contiguous gaps."""
    from ricardovsky.worker import reconstruction

    parser = argparse.ArgumentParser(prog="python -m ricardovsky.worker benchmark-racket",
                                     description=benchmark_racket.__doc__)
    parser.add_argument("video", help="library filename")
    parser.add_argument("--hand", choices=("left", "right"), help="override the player's dominant hand")
    modes = parser.add_mutually_exclusive_group()
    parser.add_argument("--cues", help="JSON stroke and optional motion cues for a single offline replay")
    parser.add_argument("--identity-file", help="JSON mapping reviewed frames to person IDs for --compare")
    parser.add_argument("--compare", action="store_true", help="fit both offline solvers and save a paired replay")
    modes.add_argument("--cache-only", action="store_true", help="save observations without scoring")
    modes.add_argument("--trial", help="replay a start-end frame interval from the report, end exclusive")
    a = parser.parse_args(args)
    if (a.cache_only and a.compare) or (a.identity_file and not a.compare):
        parser.error("--identity-file requires --compare, which cannot run with --cache-only")
    if a.cues:
        if a.cache_only or a.compare:
            parser.error("--cues runs separately from --cache-only and --compare")
        with open(a.cues) as f:
            config = json.load(f)
        print(engines(lambda: reconstruction.cue_report(CTX, a.video, config, hand=a.hand, trial_id=a.trial)))
        return
    if a.cache_only:
        sample = engines(lambda: reconstruction.prepare(CTX, a.video, hand=a.hand))
        print("Reused" if sample.reused else "Saved", sample.folder / "observations.json")
    else:
        folder = engines(lambda: reconstruction.benchmark(CTX, a.video, hand=a.hand, trial_id=a.trial,
                                                           compare=a.compare, identity_file=a.identity_file))
        print(folder / (f"trial-{a.trial}.md" if a.trial else "report.md"))


@command("benchmark-body")
def benchmark_body(args):
    """Hide body joints for 3 to 15 frames and compare the full-body fit with a straight line in time. Errors are in
    torso lengths against the pose model's own hidden detections. Reads the pose file only."""
    from ricardovsky.worker import reconstruction

    parser = argparse.ArgumentParser(prog="python -m ricardovsky.worker benchmark-body", description=benchmark_body.__doc__)
    parser.add_argument("video", help="library filename")
    parser.add_argument("--hand", choices=("left", "right"), help="override the player's dominant hand")
    parser.add_argument("--frames", type=int, default=900, help="posed frames read from the start")
    a = parser.parse_args(args)
    print(engines(lambda: reconstruction.body_report(CTX, a.video, hand=a.hand, limit=a.frames)))


@command("train-ball")
def train_ball(args):
    """Train a narrower ball net on RacketVision with today's as teacher (TLD-0045); kaggle/train_ball.py runs the same."""
    from ricardovsky.engines.ball import train

    a = train.arguments(args, rv=str(DATA.root / "datasets" / "racketvision" / "tennis"),
                        cache=str(DATA.root / "datasets" / "ball-pictures"), models=str(DATA.models))
    with CTX.db.session(read_only=True) as s:
        if s.jobs.running():
            sys.exit("a worker job is running: training needs the GPU for hours, start it when the worker is idle")
    train.train(a)


@command("eval-ball")
def eval_ball(args):
    """A ball net's F1 on RacketVision's labelled test clips (TLD-0011, TLD-0045), and its ms per frame."""
    from ricardovsky.engines.ball import evaluate

    evaluate.main(args, rv=str(DATA.root / "datasets" / "racketvision" / "tennis"), models=str(DATA.models))


@command("eval-racket")
def eval_racket(args):
    """Racket tracking on RacketVision's labelled test clips (TLD-0028): the per-frame choice, the tracker, and its fill
    with the detections hidden; --tracker scores another tracker than [racket] tracker."""
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker eval-racket", description=eval_racket.__doc__)
    p.add_argument("-o", "--out", help="also write the report here (markdown)")
    p.add_argument("--tracker", help="the tracker to score instead of [racket] tracker (held, interp, none)")
    p.add_argument("--wide", type=int, default=0, help="also hide this many frames each side of a labelled frame")
    p.add_argument("--rv", default=str(DATA.root / "datasets" / "racketvision" / "tennis"), help="as train-racket")
    a = p.parse_args(args)
    from dataclasses import asdict

    from ricardovsky.engines.racket import evaluate

    racket = engines(lambda: CTX.engines("racket", **({"tracker": a.tracker} if a.tracker else {})))
    pose, detector = CTX.pose(), racket["detector"]
    weights = detector.weights(DATA.models)
    cached = DATA.root / "eval" / "racketvision"
    if detector.name != "yolo" or pose.smoother.name != "savitzky_golay":
        from ricardovsky.storage.experiments import digest, fingerprint

        key = fingerprint({"detector": detector.name, "params": asdict(detector.params), "weights": digest(weights.read_bytes()),
                           "selector": asdict(racket["selector"].params), "pose": asdict(pose.params),
                           "smoother": pose.smoother.name, "dataset": str(Path(a.rv).resolve())})
        cached = cached / key
    evaluate.cache(Path(a.rv), cached, pose, detector, weights, selector=racket["selector"])
    clips = [json.loads(f.read_text()) for f in sorted(cached.glob("*.json"))]
    tracker = racket["tracker"]
    report = (f"# Racket tracking (TLD-0028): `{type(tracker).__name__}`\n\nParams: `{asdict(tracker.params)}`\n\n"
              + f"Detector `{detector.name}` with `{asdict(detector.params)}`, smoother `{pose.smoother.name}`\n\n"
              + evaluate.score(clips, racket["selector"], tracker, a.wide))
    print(report)
    if a.out:
        DATA.write_atomic(Path(a.out), report)


def main():
    if sys.argv[1:2] and sys.argv[1] in COMMANDS:
        return COMMANDS[sys.argv[1]](sys.argv[2:])
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker", description="Pipeline worker (TLD-0007): runs the "
                                "jobs the web app queues, one at a time, on the host GPU.",
                                epilog="python -m ricardovsky.worker pose -h: one run on a file, no DB")
    p.add_argument("--model", help="pose weights (default: [pose] model)")
    model = p.parse_args().model
    steps = engines(lambda: CTX.steps(**({"model": model} if model else {})))
    Worker(CTX, steps).run()
