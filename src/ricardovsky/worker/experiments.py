"""Stroke training and held-out comparisons (TLD-0036). Inputs come from the local read-only library."""
import io
import json
import platform
import subprocess
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from ricardovsky.domain.movement import court_track, near_only
from ricardovsky.domain.splits import reviewed
from ricardovsky.engines.strokes import kinematics, learned
from ricardovsky.engines.strokes import train as training
from ricardovsky.engines.strokes.evaluate import StrokeEvaluator
from ricardovsky.engines.strokes.relative import dominant_hand
from ricardovsky.storage.data_dir import DataDir
from ricardovsky.storage.experiments import Experiments, digest, fingerprint
from ricardovsky.worker import splits as plans
from ricardovsky.worker import stroke_options

SPOTTERS = ("learned", "hybrid", "fusion")


def registry(data):
    return Experiments(data, "strokes", learned.FILE, validate_checkpoint)


def validate_checkpoint(content, record):
    """Validate tensor shapes without allocating a second network or running inference."""
    import torch

    try:
        saved = torch.load(io.BytesIO(content), map_location="meta", weights_only=True)
        if saved["record"]["run_id"] != record["run_id"]:
            raise ValueError("wrong run ID")
        options = record.get("options", {"cues": bool(record["cues"])})
        if saved["record"].get("options", options) != options:
            raise ValueError("feature or architecture settings differ")
        channels = kinematics.channels(options)
        if saved["inputs"] != channels or saved["width"] != record["width"]:
            raise ValueError("network parameters differ")
        with torch.device("meta"):
            learned.network(saved["width"], channels, options).load_state_dict(saved["state"])
    except Exception as exc:
        raise ValueError(f"incompatible stroke checkpoint: {exc}") from exc


def inputs(data, name, use_objects):
    pose = data.pose_path(name).read_bytes()
    path = data.objects_path(name)
    objects = path.read_bytes() if use_objects and path.is_file() else None
    hashes = {"pose": digest(pose), "objects": digest(objects) if objects else None}
    return json.loads(pose), json.loads(objects) if objects is not None else None, hashes


def sequences(data, v, rules, held, record):
    name = v["filename"]
    if not data.pose_path(name).is_file():
        record["skipped"][name] = "missing pose"
        return []
    opts = record["options"]
    pose, objects, hashes = inputs(data, name, held or any(opts.get(k) for k in ("cues", "racket", "robust")))
    pose.update(camera=v["camera"], viewpoint=v.get("viewpoint"))
    hand = dominant_hand(v["hand"], objects)
    x = learned.inputs(rules, pose, hand, objects, opts) if pose["smooth"] else None
    if "reviewed" in v:
        examples = training.reviewed_examples(pose, hand, v["labels"], v["reviewed"], encoded=x,
                                              multitask=opts.get("multitask"))
    else:
        ex = training.example(pose, hand, v["labels"], encoded=x)
        examples = [ex] if ex else []
    if not examples:
        record["skipped"][name] = "empty or too short"
        return []
    record["sources"][name] = {**hashes, "annotations": fingerprint(v), "hand": hand, "labels": len(v["labels"])}
    if "reviewed" in v:
        record["sources"][name]["reviewed"] = v["reviewed"]
    return examples


def dataset(ctx, args, rules, record):
    """Frozen splits train on train only. Legacy filename and camera holdouts remain exploratory."""
    plan = plans.load(ctx.data)
    if plan and (args.test or args.test_camera):
        raise ValueError("a frozen split cannot be overridden with --test or --test-camera")
    holdout = "validation" if plan else "test"
    record["split_hash"] = plan["hash"] if plan else None
    record["protocol"]["coverage"] = "reviewed" if reviewed(plan) else "legacy"
    reserved = stroke_options.reserve(plan, args)
    videos, cameras = library(ctx, plan)
    held = holdouts(args, plan, cameras, holdout)
    splits = {"train": {}, holdout: {}}
    if reserved:
        splits["calibration"] = {}
    test = {}
    record.update(sources={}, skipped={})
    for v in videos:
        name = v["filename"]
        examples = sequences(ctx.data, v, rules, name in held, record)
        if examples:
            role = "calibration" if name in reserved else (holdout if name in held else "train")
            splits[role][name] = examples
            if name in held:
                test[name] = v
    if plan and (lost := {n: why for n, why in record["skipped"].items() if n in held}):
        raise ValueError(f"unusable frozen inputs: {lost}")
    validate_split(args, splits, cameras)
    return assembled(record, cameras, splits, test)


def assembled(record, cameras, splits, test):
    sources = record["sources"]
    record["videos"] = {key: sorted(rows) for key, rows in splits.items()}
    record["cameras"] = {name: cameras.get(name) for name in sources}
    record["datasets"] = {key: fingerprint({name: sources[name] for name in rows}) for key, rows in splits.items()}
    for split, names in record["videos"].items():
        print(f"{split}: " + (", ".join(f"{n} ({sources[n]['labels']} strokes, camera {cameras.get(n) or '?'})" for n in names)
                              or "none"))
    return {key: [ex for group in rows.values() for ex in group] for key, rows in splits.items()}, test


def library(ctx, plan):
    with ctx.db.session(read_only=True) as s:
        videos = plans.select(s, plan, {"train", "validation"})
        cameras = s.videos.cameras()
        views = s.videos.viewpoints()
        for v in videos:
            v["camera"] = cameras.get(v["filename"])
            if isinstance(views, dict) and v["filename"] in views:
                v["viewpoint"] = views[v["filename"]]
            v["shots"] = s.court.shots_of(v["filename"])
    return videos, cameras


def holdouts(args, plan, cameras, holdout):
    if plan:
        return {n for n, r in plan["recordings"].items() if r["split"] == holdout}
    return set(args.test) | {name for name, camera in cameras.items() if args.test_camera and camera == args.test_camera}


def validate_split(args, splits, cameras):
    if "calibration" in splits and not splits["calibration"]:
        raise ValueError("calibration group has no reviewed inputs")
    missing = set(args.test) - splits.get("test", {}).keys()
    if missing:
        raise ValueError("no usable labelled pose for holdout: " + ", ".join(sorted(missing)))
    if args.test_camera and not any(cameras.get(name) == args.test_camera for name in splits["test"]):
        raise ValueError(f"no usable labelled videos for camera {args.test_camera}")
    if not splits["train"]:
        raise ValueError("no labelled video with a pose file to train on")


def prediction(spotter, v, pose, objects, shots):
    pose.update(camera=v.get("camera"), viewpoint=v.get("viewpoint"))
    hand = dominant_hand(v["hand"], objects)
    pred, far = near_only(spotter.detect(pose, hand, objects), court_track(pose, shots), pose["fps"])
    scope = {k: v[k] for k in ("reviewed", "duration_s", "players") if k in v}
    return {"name": v["filename"], "fps": v["fps"], "labels": v["labels"], "pred": pred, "far": far,
            "view": v.get("viewpoint") or v.get("camera") or "unknown", **scope}


def report(data, test, sources, spotters, net):
    results = {key: [] for key in spotters}
    for name, v in test.items():
        pose, objects, hashes = inputs(data, name, True)
        if any(sources[name][key] != value for key, value in hashes.items()):
            raise ValueError(f"{name}: pose or objects changed during training")
        for key, spotter in spotters.items():
            if key != "fusion":
                spotter.net = net
            start = time.perf_counter()
            row = prediction(spotter, v, pose, objects, v["shots"])
            results[key].append({**row, "inference_s": time.perf_counter() - start})
    scores = {key: StrokeEvaluator(rows) for key, rows in results.items()}
    return ("\n".join(f"# {key} on the held-out videos\n\n{score.report()}" for key, score in scores.items()),
            {key: breakdown(score, results[key]) for key, score in scores.items()})


def breakdown(score, rows):
    groups = {}
    for row in rows:
        groups.setdefault(row.get("view", "unknown"), []).append(row)
    return {**score.diagnostics(),
            "views": {key: StrokeEvaluator(group).diagnostics() for key, group in groups.items()},
            "videos": {v["name"]: StrokeEvaluator([v]).diagnostics() for v in rows}}


def metadata(args, spotters):
    try:
        revision = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"], check=False,
                                  capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        revision = ""
    params = {key: asdict(s.params) for key, s in spotters.items()}
    return {"commit": revision.removesuffix("-dirty") or None, "dirty": revision.endswith("-dirty") if revision else None,
            "protocol": {"frame_fps": learned.FPS, "classes": learned.CLASSES, "event_scoring": "exclusive-contact-or-span-v2"},
            "steps": args.steps, "speed": args.speed, "seed": args.seed,
            "width": 64, "batch": 16, "lr": 0.002, "crop": training.CROP, "speed_probability": training.SPEED_P,
            "cues": args.cues and {"fusion": params["fusion"]},
            "spotters": params, "test_camera": args.test_camera, "requested_test": args.test,
            "runtime": {"python": platform.python_version(), "torch": version("torch"), "numpy": version("numpy"),
                        "device": "cpu", "machine": platform.machine(), "platform": platform.platform()}}


def run(ctx, args):
    store = registry(ctx.data)
    if args.out:
        store.check_export(args.out)
    spotters = {name: ctx.engines("strokes", spotter=name)["spotter"] for name in SPOTTERS}
    if args.out and any(s.params.weights and Path(s.params.weights).resolve() in (args.out.resolve(), args.out.with_suffix(".json").resolve())
                        for key, s in spotters.items() if key != "fusion"):
        raise ValueError("--out cannot point to configured inference weights")
    settings = stroke_options.configure(args, spotters)
    record = {**metadata(args, spotters), "options": settings}
    with store.run(record) as folder:
        execute(ctx, args, spotters, record, settings, folder)
    print(f"saved {folder.name} (active weights unchanged)")
    if args.out:
        store.export(folder.name, args.out)
        print("exported ->", args.out)


def execute(ctx, args, spotters, record, settings, folder):
    print(f"experiment: {folder}", flush=True)
    splits, test = dataset(ctx, args, spotters["fusion"], record)
    DataDir.write_atomic(folder / "manifest.json", json.dumps(record, indent=2))
    options = {k: record[k] for k in ("steps", "speed", "seed", "width", "batch", "lr")}
    if settings.get("multitask"):
        settings["timed"] = any((y[:, 1] == 1).any().item() for _, y in splits["train"])
    net = training.train(splits["train"], options=settings, log=lambda m: print(m, flush=True), **options)
    stroke_options.finish(net, splits, record, folder)
    for key, rows in splits.items():
        if rows:
            record[key] = training.frame_scores(net, rows)
            print(f"{key}, per frame:", record[key])
    if test:
        text, record["events"] = report(ctx.data, test, record["sources"], spotters, net)
        DataDir.write_atomic(folder / "report.md", text)
        print(text)
    training.save(net, folder / (learned.FILE + ".part"), record["width"], {k: v for k, v in record.items() if k != "status"})


def summary(record):
    videos = record.get("videos", {})
    held = "validation" if "validation" in videos else "test"
    return (f"{record['run_id']}  {record.get('status', '?')}  started={record.get('started', '?')}  "
            f"train/{held}={len(videos.get('train', []))}/{len(videos.get(held, []))}  "
            f"steps={record.get('steps')}  seed={record.get('seed')}  "
            f"speed={record.get('speed')}  cues={bool(record.get('cues'))}  "
            f"train_accuracy={record.get('train', {}).get('accuracy', '-')}  "
            f"{held}_accuracy={record.get(held, {}).get('accuracy', '-')}")


def compare(records):
    if any(r.get("status") != "completed" for r in records):
        raise ValueError("comparison requires completed runs")
    lines = [summary(r) for r in records]
    same_protocol = all(r["protocol"] == records[0]["protocol"] for r in records)
    if not same_protocol:
        lines.append("WARNING: different scoring protocols")
    if any(r["spotters"] != records[0]["spotters"] for r in records):
        lines.append("Spotter parameters differ. Inspect the run manifests for details.")
    if len({r.get("split_hash") for r in records}) > 1:
        same_protocol = False
        lines.append("WARNING: different frozen partitions")
    for split in sorted(set().union(*(r["datasets"] for r in records))):
        same = len({r["datasets"].get(split) for r in records}) == 1
        if not same:
            lines.append(f"WARNING: different {split} inputs or labels")
        scores = [r.get(split, {}) for r in records]
        if split != "train" and same and same_protocol and all(scores):
            for r in records[1:]:
                delta = r[split]["accuracy"] - scores[0]["accuracy"]
                lines.append(f"{r['run_id']} {split} accuracy change from first: {delta:+.3f}")
        for name in sorted(set().union(*(s.get("f1", {}) for s in scores))):
            lines.append(f"{split} F1 {name}: " + "  ".join(str(s.get("f1", {}).get(name, "-")) for s in scores))
    return "\n".join(lines)
