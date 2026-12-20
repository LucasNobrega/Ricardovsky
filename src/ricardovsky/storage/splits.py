"""Read the frozen partition and verify its assignment without importing the worker."""
import json

from ricardovsky.domain.splits import partition
from ricardovsky.storage.experiments import fingerprint


def check_library(rows, library):
    for name, spec in rows.items():
        if name not in library:
            raise ValueError(f"{name} missing from library")
        if any(spec.get(k) != value for k, value in library[name].items()):
            raise ValueError(f"{name}: player or duration changed since inventory")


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
    if partition(doc["recordings"], doc["seed"]) != doc["recordings"]:
        raise ValueError("invalid frozen assignments")
    return doc
