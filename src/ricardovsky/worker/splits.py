"""Prepare and verify the shared local split file. No model loads, video decoding or DB writes."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ricardovsky.domain.splits import PARTITIONS, components, partition, reviewed_labels
from ricardovsky.storage.experiments import digest, fingerprint


def save_new(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(doc, indent=2, sort_keys=True))
        os.link(staged, path)


def check_library(rows, library):
    for name, spec in rows.items():
        if name not in library:
            raise ValueError(f"{name} missing from library")
        if any(spec.get(k) != value for k, value in library[name].items()):
            raise ValueError(f"{name}: player or duration changed since inventory")


def summarize(doc, library):
    rows = doc["recordings"]
    check_library(rows, library)
    print(f"{len(list(components(rows)))} independent groups, split {doc['hash']}")
    for split in PARTITIONS:
        selected = [n for n, r in rows.items() if r["split"] == split]
        seconds = sum(b - a for n in selected for a, b in rows[n]["reviewed"])
        players = {p.strip().casefold() for n in selected for p in rows[n]["players"]}
        print(f"{split}: {len(selected)} recordings, {len(players)} players, {seconds:g} reviewed seconds: {', '.join(sorted(selected))}")
        if not seconds and any(r["reviewed"] for r in rows.values()):
            raise ValueError(f"missing reviewed intervals for {split}")


def plan(ctx, args):
    root = ctx.data.root / "splits"
    draft, frozen = root / "recordings.json", root / "frozen.json"
    with ctx.db.session(read_only=True) as session:
        library = session.videos.recordings()
    if args.init:
        if frozen.exists():
            raise ValueError("a frozen split already exists")
        rows = {name: {**v, "players": [f"player-{v['player_id']}"] if v["player_id"] is not None else [],
                       "session": "", "source": "", "reviewed": [], "split": None} for name, v in library.items()}
        save_new(draft, rows)
        print(f"Edit {draft} with all player IDs, session, source and reviewed intervals before freezing.")
        return
    if frozen.exists():
        if args.freeze:
            raise ValueError("refusing to replace an existing frozen split")
        doc = load(ctx.data)
    else:
        rows = partition(json.loads(draft.read_text()), args.seed)
        doc = {"schema": 1, "seed": args.seed, "recordings": rows}
        doc["hash"] = fingerprint(doc)
    summarize(doc, library)
    if args.freeze:
        # Before publishing, verify annotation boundaries even on the reserved clips.
        if any(r["reviewed"] for r in doc["recordings"].values()):
            with ctx.db.session(read_only=True) as session:
                select(session, doc, set(PARTITIONS))
        save_new(frozen, doc)
        print(f"Frozen -> {frozen}")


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


def select(session, doc, roles):
    if doc is None:
        return session.strokes.labelled()
    rows = doc["recordings"]
    check_library(rows, session.videos.recordings())
    names = {n for n, r in rows.items() if r["split"] in roles and r["reviewed"]}
    if roles - {rows[n]["split"] for n in names}:
        raise ValueError(f"missing reviewed footage for requested partitions: {sorted(roles)}")
    videos = session.strokes.labelled(names)
    for v in videos:
        row = rows[v["filename"]]
        v.update(reviewed=row["reviewed"], duration_s=row["duration_s"], players=row["players"])
        v["labels"] = reviewed_labels(v["labels"], row["reviewed"])
    return videos


def check_weights(data, spotter, doc):
    """Avoid presenting an old all-data network as an independent evaluation."""
    if not hasattr(spotter.params, "weights"):
        return
    from ricardovsky.engines.strokes.learned import FILE

    path = Path(spotter.params.weights) if spotter.params.weights else data.models / FILE
    record = json.loads(path.with_suffix(".json").read_text())
    if record.get("split_hash") != doc["hash"] or record.get("sha256") != digest(path.read_bytes()):
        raise ValueError("use a verified stroke model trained with this frozen split")


def racket_partition(ctx):
    doc = load(ctx.data)
    if doc is None:
        return None, None
    with ctx.db.session(read_only=True) as session:
        check_library(doc["recordings"], session.videos.recordings())
    roles = {"validation": "val", "train": "train", "test": "test"}
    return {n: roles[r["split"]] for n, r in doc["recordings"].items()}, doc["hash"]


def check_racket_export(ctx, own):
    _, expected = racket_partition(ctx)
    manifest = own / "manifest.json"
    actual = json.loads(manifest.read_text()).get("split_hash") if manifest.is_file() else None
    if actual != expected:
        raise ValueError("racket export and split differ. Run make dataset-racket before training.")
    return expected


def check_import(weights, own, expected):
    """A frozen Kaggle run must have the receipt from this training/validation export."""
    if not expected or not weights:
        return
    path = Path(weights)
    receipt = path.with_suffix(".json")
    if not receipt.is_file():
        raise ValueError(f"missing Kaggle receipt {receipt}")
    exported = json.loads((own / "development.json").read_text())
    if exported.get("split_hash") != expected or json.loads(receipt.read_text()) != {**exported, "sha256": digest(path.read_bytes())}:
        raise ValueError("weights do not match the frozen Kaggle export")
