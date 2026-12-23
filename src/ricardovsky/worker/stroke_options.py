"""Experiment controls and provenance for Phase 10."""
import json
import math
from dataclasses import asdict, replace

from ricardovsky.domain.splits import groups, reviewed
from ricardovsky.engines.strokes import learned, supervision
from ricardovsky.storage.data_dir import DataDir

FEATURES = ("robust", "bio", "view", "augment", "racket", "graph", "multiscale", "multitask",
            "hard_negatives", "prioritize", "pretrain", "cues", "turn")


def configure(args, spotters):
    for key, spotter in spotters.items():
        changes = {k: True for k in ("decode_v2", "valid_contacts", "candidate_fusion")
                   if getattr(args, k) and hasattr(spotter.params, k)}
        if key != "hybrid":
            changes.pop("candidate_fusion", None)
        spotter.params = replace(spotter.params, **changes)
    options = {k: getattr(args, k) for k in FEATURES if getattr(args, k)}
    if args.cues or args.racket:
        options["fusion_params"] = asdict(spotters["fusion"].params)
    return options


def reserve(plan, args):
    if not reviewed(plan) and (args.calibrate or args.hard_negatives or args.prioritize or args.multitask):
        raise ValueError("calibration, mining, prioritization and multi-task training require a frozen split with reviewed intervals")
    if not args.calibrate:
        return set()
    if plan["recordings"].get(args.calibrate, {}).get("split") != "train":
        raise ValueError("calibration must use a frozen train recording")
    return set(next(group for group in groups(plan) if args.calibrate in group))


def finish(net, splits, record, folder):
    if "calibration" in splits:
        record["calibration_fit"] = supervision.calibrate(net, splits["calibration"], splits["validation"])
    if record["options"].get("prioritize"):
        origins = [(name, math.ceil(a * learned.FPS)) for name in record["videos"]["train"]
                   for a, _ in record["sources"][name]["reviewed"]]
        queue = supervision.priorities(net, splits["train"], origins)
        DataDir.write_atomic(folder / "review.json", json.dumps(queue, indent=2))
        record["review_candidates"] = len(queue)
