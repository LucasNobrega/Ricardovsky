"""Stroke training and held-out comparisons (TLD-0036). Inputs come from the local read-only library."""
import io
import json
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from ricardovsky.domain.movement import court_track, near_only
from ricardovsky.engines.strokes import learned
from ricardovsky.engines.strokes import train as training
from ricardovsky.engines.strokes.evaluate import evaluate
from ricardovsky.storage.data_dir import DataDir
from ricardovsky.storage.experiments import Experiments, digest, fingerprint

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
        channels = learned.N_FEATURES + (learned.N_CUES if record["cues"] else 0)
        if saved["inputs"] != channels or saved["width"] != record["width"]:
            raise ValueError("network parameters differ")
        with torch.device("meta"):
            learned.network(saved["width"], channels).load_state_dict(saved["state"])
    except Exception as exc:
        raise ValueError(f"incompatible stroke checkpoint: {exc}") from exc


def inputs(data, name, use_objects):
    pose = data.pose_path(name).read_bytes()
    path = data.objects_path(name)
    objects = path.read_bytes() if use_objects and path.is_file() else None
    hashes = {"pose": digest(pose), "objects": digest(objects) if objects else None}
    return json.loads(pose), json.loads(objects) if objects is not None else None, hashes


def dataset(ctx, args, rules, record):
    """Read labels once. Keep only features and targets in memory during training."""
    with ctx.db.session(read_only=True) as s:
        videos = s.strokes.labelled()
        cameras = s.videos.cameras()
        for v in videos:
            v["camera"] = cameras.get(v["filename"])
            v["shots"] = s.court.shots_of(v["filename"])

    held = set(args.test) | {name for name, camera in cameras.items() if args.test_camera and camera == args.test_camera}
    splits = {"train": {}, "test": {}}
    test = {}
    sources = record["sources"] = {}
    skipped = record["skipped"] = {}
    for v in videos:
        name = v["filename"]
        if not ctx.data.pose_path(name).is_file():
            skipped[name] = "missing pose"
            continue
        pose, objects, hashes = inputs(ctx.data, name, args.cues or name in held)
        hand = v["hand"] or "right"
        extra = learned.cues(rules, pose, hand, objects) if args.cues else None
        ex = training.example(pose, hand, v["labels"], extra)
        if ex is None:
            skipped[name] = "empty or too short"
            continue
        sources[name] = {**hashes, "annotations": fingerprint(v), "hand": hand, "labels": len(v["labels"])}
        splits["test" if name in held else "train"][name] = ex
        if name in held:
            test[name] = v
    validate_split(args, splits, cameras)
    record["videos"] = {key: sorted(rows) for key, rows in splits.items()}
    record["cameras"] = {name: cameras.get(name) for name in sources}
    record["datasets"] = {key: fingerprint({name: sources[name] for name in rows}) for key, rows in splits.items()}
    for split, names in record["videos"].items():
        print(f"{split}: " + (", ".join(f"{n} ({sources[n]['labels']} strokes, camera {cameras.get(n) or '?'})" for n in names)
                              or "none"))
    return splits, test


def validate_split(args, splits, cameras):
    missing = set(args.test) - splits["test"].keys()
    if missing:
        raise ValueError("no usable labelled pose for holdout: " + ", ".join(sorted(missing)))
    if args.test_camera and not any(cameras.get(name) == args.test_camera for name in splits["test"]):
        raise ValueError(f"no usable labelled videos for camera {args.test_camera}")
    if not splits["train"]:
        raise ValueError("no labelled video with a pose file to train on")


def prediction(spotter, v, pose, objects, shots):
    pred, far = near_only(spotter.detect(pose, v["hand"] or "right", objects), court_track(pose, shots), pose["fps"])
    return {"name": v["filename"], "fps": v["fps"], "labels": v["labels"], "pred": pred, "far": far}


def report(data, test, sources, spotters, net):
    results = {key: [] for key in spotters}
    for name, v in test.items():
        pose, objects, hashes = inputs(data, name, True)
        if any(sources[name][key] != value for key, value in hashes.items()):
            raise ValueError(f"{name}: pose or objects changed during training")
        for key, spotter in spotters.items():
            if key != "fusion":
                spotter.net = net
            results[key].append(prediction(spotter, v, pose, objects, v["shots"]))
    return "\n".join(f"# {key} on the held-out videos\n\n{evaluate(rows)}" for key, rows in results.items())


def metadata(args, spotters):
    try:
        revision = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"], check=False,
                                  capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        revision = ""
    params = {key: asdict(s.params) for key, s in spotters.items()}
    return {"commit": revision.removesuffix("-dirty") or None, "dirty": revision.endswith("-dirty") if revision else None,
            "protocol": {"frame_fps": learned.FPS, "classes": learned.CLASSES, "event_scoring": "contact-or-span-v1"},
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
    record = metadata(args, spotters)
    with store.run(record) as folder:
        print(f"experiment: {folder}", flush=True)
        splits, test = dataset(ctx, args, spotters["fusion"], record)
        DataDir.write_atomic(folder / "manifest.json", json.dumps(record, indent=2))
        options = {k: record[k] for k in ("steps", "speed", "seed", "width", "batch", "lr")}
        net = training.train(list(splits["train"].values()), log=lambda m: print(m, flush=True), **options)
        for key, rows in splits.items():
            if rows:
                record[key] = training.frame_scores(net, list(rows.values()))
                print(f"{key}, per frame:", record[key])
        if test:
            text = report(ctx.data, test, record["sources"], spotters, net)
            DataDir.write_atomic(folder / "report.md", text)
            print(text)
        training.save(net, folder / (learned.FILE + ".part"), record["width"], {k: v for k, v in record.items() if k != "status"})
    print(f"saved {folder.name} (active weights unchanged)")
    if args.out:
        store.export(folder.name, args.out)
        print("exported ->", args.out)


def summary(record):
    videos = record.get("videos", {})
    return (f"{record['run_id']}  {record.get('status', '?')}  started={record.get('started', '?')}  "
            f"train/test={len(videos.get('train', []))}/{len(videos.get('test', []))}  "
            f"steps={record.get('steps')}  seed={record.get('seed')}  "
            f"speed={record.get('speed')}  cues={bool(record.get('cues'))}  "
            f"train_accuracy={record.get('train', {}).get('accuracy', '-')}  "
            f"test_accuracy={record.get('test', {}).get('accuracy', '-')}")


def compare(records):
    if any(r.get("status") != "completed" for r in records):
        raise ValueError("comparison requires completed runs")
    lines = [summary(r) for r in records]
    same_protocol = all(r["protocol"] == records[0]["protocol"] for r in records)
    if not same_protocol:
        lines.append("WARNING: different scoring protocols")
    if any(r["spotters"] != records[0]["spotters"] for r in records):
        lines.append("Spotter parameters differ. Inspect the run manifests for details.")
    for split in ("train", "test"):
        same = len({r["datasets"][split] for r in records}) == 1
        if not same:
            lines.append(f"WARNING: different {split} inputs or labels")
        scores = [r.get(split, {}) for r in records]
        if split == "test" and same and same_protocol and all(scores):
            for r in records[1:]:
                delta = r[split]["accuracy"] - scores[0]["accuracy"]
                lines.append(f"{r['run_id']} test accuracy change from first: {delta:+.3f}")
        for name in sorted(set().union(*(s.get("f1", {}) for s in scores))):
            lines.append(f"{split} F1 {name}: " + "  ".join(str(s.get("f1", {}).get(name, "-")) for s in scores))
    return "\n".join(lines)
