"""The worker's command line (TLD-0007, 0010, 0011, 0013).

usage: make worker   (python -m ricardovsky.worker [--model yolo26m-pose.pt]; [paths] in ricardovsky.toml like the app)
       Engine settings: [pose], [court], [ball], [racket], [strokes] in ricardovsky.toml (TLD-0008, TLD-0015), read once
       at start; a bad name or value stops the worker.
       make pose     (python -m ricardovsky.worker pose VIDEO [-o OUT] [--render MP4] [--model ...]: one run, no DB, no queue)
       make eval-strokes (python -m ricardovsky.worker eval-strokes [-o REPORT.md] [--spotter rules|fusion]: stroke spotting vs the labels, DB read-only)
       make dataset-racket (python -m ricardovsky.worker dataset-racket: our racket labels as a dataset, TLD-0027)
       make train-racket (python -m ricardovsky.worker train-racket: racket keypoints fine-tuned on RacketVision, TLD-0011)
       make train-strokes (python -m ricardovsky.worker train-strokes [--test VIDEO]: the learned stroke spotter, TLD-0031)
       make eval-racket (python -m ricardovsky.worker eval-racket [-o REPORT.md] [--tracker held|interp|none] [--wide N]:
                     racket tracking vs RacketVision's test labels, TLD-0028; the first run caches detections, GPU)
       make deploy   (python -m ricardovsky.worker service: installs and restarts the worker as a systemd user service, TLD-0013)
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from ricardovsky.app import App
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


@command("eval-strokes")
def eval_strokes(args):
    """Stroke spotting on every labelled video with a pose file (and its objects file), scored against its labels
    (TLD-0010, TLD-0016); --spotter scores another spotter than [strokes] spotter."""
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker eval-strokes", description=eval_strokes.__doc__)
    p.add_argument("-o", "--out", help="also write the report here (markdown)")
    p.add_argument("--spotter", help="the spotter to score instead of [strokes] spotter (rules, fusion, learned, hybrid)")
    a = p.parse_args(args)
    from dataclasses import asdict

    from ricardovsky.engines.strokes.evaluate import evaluate

    spotter = engines(lambda: CTX.engines("strokes", **({"spotter": a.spotter} if a.spotter else {})))["spotter"]
    videos, missing = predictions(spotter)
    far = sum(v.pop("far") for v in videos)
    report = (f"# Stroke spotting (TLD-0010, TLD-0016): `{type(spotter).__name__}`\n\nParams: `{asdict(spotter.params)}`\n\n"
              f"Strokes with their contact on the far half of the court, dropped as the far player's (TLD-0017): {far}.\n\n"
              "The thresholds were set while looking at the videos labelled on 2026-12-18, so their numbers are optimistic; "
              "videos labelled later are the honest test.\n\n"
              + (f"No pose file, skipped: {', '.join(missing)}\n\n" if missing else "") + evaluate(videos))
    print(report)
    if a.out:
        DATA.write_atomic(Path(a.out), report)


def predictions(spotter, only=None):
    """[{name, fps, labels, pred, far}] of every labelled video with a pose file (far: far-half strokes dropped, as the
    strokes step drops them), and the labelled ones without one; only: these filenames."""
    from ricardovsky.domain.movement import court_track, near_only

    videos, missing = [], []
    with CTX.db.session(read_only=True) as s:  # read-only: labels never change here
        labelled = [(v, s.court.shots_of(v["filename"])) for v in s.strokes.labelled()]
    for v, shots in labelled:
        if only is not None and v["filename"] not in only:
            continue
        path = DATA.pose_path(v["filename"])
        if not path.is_file():
            missing.append(v["filename"])
            continue
        pose, objects = json.loads(path.read_text()), DATA.objects_path(v["filename"])
        objects = json.loads(objects.read_text()) if objects.is_file() else None
        pred, far = near_only(spotter.detect(pose, v["hand"] or "right", objects), court_track(pose, shots), pose["fps"])
        videos.append({"name": v["filename"], "fps": v["fps"], "labels": v["labels"], "pred": pred, "far": far})
    return videos, missing


@command("train-strokes")
def train_strokes(args):
    """Train the learned stroke spotter (TLD-0031) on every labelled video with a pose file, CPU or GPU, minutes;
    --test VIDEO holds a video out and scores it per frame, and as strokes: learned, hybrid (TLD-0033) and fusion."""
    p = argparse.ArgumentParser(prog="python -m ricardovsky.worker train-strokes", description=train_strokes.__doc__)
    p.add_argument("--test", action="append", default=[], metavar="VIDEO", help="a video filename to hold out (repeat it)")
    p.add_argument("--test-camera", choices=["behind", "court", "side"],
                   help="hold out every video with this camera (Details): a view the model never trained on")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--speed", type=float, default=8.0, help="crops played up to this many times slower or faster (1: off, #69)")
    p.add_argument("--cues", action="store_true", help="the rules' when as input too (TLD-0033 step 2): retrain after a [strokes] change")
    p.add_argument("-o", "--out", help="the weights (default: data/models/strokes-tcn.pt)")
    a = p.parse_args(args)
    from dataclasses import asdict

    from ricardovsky.engines.strokes.evaluate import evaluate
    from ricardovsky.engines.strokes.learned import FILE, cues
    from ricardovsky.engines.strokes.train import example, frame_scores, save, train

    out = Path(a.out) if a.out else DATA.models / FILE

    with CTX.db.session(read_only=True) as s:
        labelled = s.strokes.labelled()
        cams = s.videos.cameras() if CTX.db.version() >= 9 else {}  # the camera column comes with schema 9 (make deploy)
    if a.test_camera and not cams:
        sys.exit("--test-camera: the DB has no camera column yet: start the app once (make deploy)")
    test = set(a.test) | {f for f, c in cams.items() if a.test_camera and c == a.test_camera}
    sets = {"train": {}, "test": {}}
    rules = engines(lambda: CTX.engines("strokes", spotter="fusion"))["spotter"] if a.cues else None
    for v in labelled:
        path, hand = DATA.pose_path(v["filename"]), v["hand"] or "right"
        pose = path.is_file() and json.loads(path.read_text())
        objects = DATA.objects_path(v["filename"])
        objects = json.loads(objects.read_text()) if pose and rules and objects.is_file() else None
        ex = pose and example(pose, hand, v["labels"], cues(rules, pose, hand, objects) if rules else None)
        if ex:
            sets["test" if v["filename"] in test else "train"][v["filename"]] = (ex, len(v["labels"]))
    for split, vs in sets.items():
        print(f"{split}: " + (", ".join(f"{name} ({n} strokes, camera {cams.get(name) or '?'})" for name, (_, n) in vs.items())
                              or "none"))
    if not sets["train"]:
        sys.exit("no labelled video with a pose file to train on")
    net = train([ex for ex, _ in sets["train"].values()], steps=a.steps, log=lambda m: print(m, flush=True), speed=a.speed)
    record = {"videos": {k: sorted(v) for k, v in sets.items()}, "cameras": {f: cams.get(f) for vs in sets.values() for f in vs},
              "steps": a.steps, "speed": a.speed, "cues": a.cues and {"fusion": asdict(rules.params)},
              "commit": subprocess.run(["git", "describe", "--always", "--dirty"], check=False, capture_output=True, text=True).stdout.strip() or None,
              "train": frame_scores(net, [ex for ex, _ in sets["train"].values()])}
    print("train, per frame:", record["train"])
    if sets["test"]:
        record["test"] = frame_scores(net, [ex for ex, _ in sets["test"].values()])
        print("test, per frame:", record["test"])
        for name in ("learned", "hybrid", "fusion"):  # with [strokes]' settings; the two nets the one just trained
            spotter = engines(lambda n=name: CTX.engines("strokes", spotter=n))["spotter"]
            spotter.net = net if name != "fusion" else None
            videos, _ = predictions(spotter, set(sets["test"]))
            print(f"\n# {type(spotter).__name__} on the held-out videos\n\n" + evaluate(videos))
    out.parent.mkdir(parents=True, exist_ok=True)
    save(net, out, 64, record)
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print("->", out)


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
    video; [labelling] racket_test names the test videos (TLD-0027). Rewritten whole each time."""
    argparse.ArgumentParser(prog="python -m ricardovsky.worker dataset-racket", description=dataset_racket.__doc__).parse_args(args)
    from ricardovsky.engines.racket.train import RacketExport

    if CTX.db.version() < 8:
        sys.exit("the DB has no labels table yet: start the app once (make deploy) so it migrates the DB")
    with CTX.db.session(read_only=True) as s:
        rows = s.labels.done("racket")
    m = RacketExport(DATA.video_path, CTX.settings.labelling.racket_test).write(rows, DATA.root / "datasets" / "racket-own")
    for name, v in m["videos"].items():
        print(f"{v['split']:5} {name}: {v['frames']} frames, {v['objects']} rackets" + (f", {v['missing']} not decoded" if v["missing"] else ""))
    print(f"frames {m['frames']}, rackets {m['objects']} -> {DATA.root / 'datasets' / 'racket-own'}")


@command("train-racket")
def train_racket(args):
    """Fine-tune YOLO26-pose on RacketVision's tennis rackets, and on ours when make dataset-racket made them
    (TLD-0027); score the new and the current model on both test sets, and keep the new one only if it does better."""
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
    )
    from ricardovsky.engines.racket.yolo import YoloRacketDetector

    with CTX.db.session(read_only=True) as s:
        if s.jobs.running():
            sys.exit("a worker job is running: training needs the GPU for hours, start it when the worker is idle")
    t, own = RacketTrainer(a.rv, DATA.root / "datasets" / "racket-yolo"), DATA.root / "datasets" / "racket-own"
    if not (t.out / "data.yaml").is_file():
        t.fetch()
        print("frames:", t.prepare(), flush=True)
    has_own = (own / "manifest.json").is_file()
    data = both_yaml([t.out, own], own.parent / "racket-both.yaml") if has_own else None
    best = Path(a.weights) if a.weights else t.train(epochs=a.epochs, hours=a.hours, project=str(DATA.models / "racket-runs"), data=data)
    tests = {"racketvision": t.out, **({"own": own} if has_own and (own / "images" / "test").is_dir() else {})}

    def scores(weights):
        out = {}
        for name, root in tests.items():
            pck, per, recall, n = t.pck(weights, root=root)
            out[name] = {"pck": pck, "per_keypoint": per, "box_recall": recall, "rackets": n}
            print(f"  {name} test: PCK@0.1 {pck:.3f} {per}, box recall {recall:.3f} over {n} rackets", flush=True)
        return out

    current = DATA.models / YoloRacketDetector.FILE
    print("new model:")
    new = scores(best)
    print("current model:")
    cur = scores(current) if current.is_file() else None
    ok, why = better(new, cur, CTX.settings.labelling.min_test_rackets)
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], check=False, capture_output=True, text=True).stdout.strip()
    datasets = [{"name": "racketvision"}] + ([{"name": "racket-own", **{k: v for k, v in json.loads((own / "manifest.json").read_text()).items()
                                                                       if k in ("frames", "objects", "hash")}}] if has_own else [])
    record = {"datasets": datasets, "commit": commit or None, "training": {"base": "yolo26s-pose.pt", "imgsz": 960, "epochs": a.epochs,
              "batch": 8, "hours": a.hours, **({"where": "kaggle/train_racket.py"} if a.weights else {})}, "metrics": new, "weights": str(best)}
    if ok:
        print(f"promoted ({why}) ->", promote(DATA.models, YoloRacketDetector.FILE, best, record))
    else:
        print(f"kept the current model ({why}); the new weights stay in {best}")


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
    cached = DATA.root / "eval" / "racketvision"
    evaluate.cache(Path(a.rv), cached, CTX.pose(), racket["detector"], racket["detector"].weights(DATA.models))
    clips = [json.loads(f.read_text()) for f in sorted(cached.glob("*.json"))]
    tracker = racket["tracker"]
    report = (f"# Racket tracking (TLD-0028): `{type(tracker).__name__}`\n\nParams: `{asdict(tracker.params)}`\n\n"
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
