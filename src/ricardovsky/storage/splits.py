"""Read the frozen partition and verify its assignment without importing the worker."""
import json

from ricardovsky.domain.splits import partition
from ricardovsky.storage.experiments import fingerprint


def check_library(plan, library):
    """The evaluation recordings are still the frozen ones. A training recording may go or change. By footage, naming a
    player later links nothing."""
    for name, spec in plan["recordings"].items():
        held = spec["split"] != "train"
        if name not in library:
            if held:
                raise ValueError(f"{name} missing from library")
            continue
        now = library[name]
        if held and spec["duration_s"] != now["duration_s"]:
            raise ValueError(f"{name}: duration changed since inventory")
        if plan.get("by") != "footage" and spec.get("player_id") != now["player_id"]:
            raise ValueError(f"{name}: player changed since inventory")


def roles(plan, library):
    """{filename: partition}. By footage, a recording added after the freeze trains and never evaluates. One exactly as
    long as an evaluation recording is taken for a renamed copy and gets no role. By player, new ones stay out: they
    may show a player of the evaluation."""
    check_library(plan, library)
    out = {n: r["split"] for n, r in plan["recordings"].items()}
    if plan.get("by") == "footage":
        held = {r["duration_s"] for r in plan["recordings"].values() if r["split"] != "train"}
        out |= {n: "train" for n, v in library.items() if n not in out and v["duration_s"] not in held}
    return out


def load(data):
    root = data.root / "splits"
    frozen = root / "frozen.json"
    if not frozen.exists():
        if (root / "recordings.json").exists():
            raise ValueError("unfinished split draft: review it and run make split-dataset ARGS=--freeze")
        return None
    doc = json.loads(frozen.read_text())
    if not isinstance(doc, dict) or doc.get("schema") != 1 or not {"hash", "seed", "recordings"} <= doc.keys():
        raise ValueError("invalid frozen split")
    if doc["hash"] != fingerprint({k: v for k, v in doc.items() if k != "hash"}):
        raise ValueError("frozen split checksum mismatch")
    if partition(doc["recordings"], doc["seed"], doc.get("by", "player")) != doc["recordings"]:
        raise ValueError("invalid frozen assignments")
    return doc
