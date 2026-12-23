"""Prepare and verify the shared local split file. No model loads, video decoding or DB writes."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ricardovsky.domain.splits import (
    PARTITIONS,
    groups,
    partition,
    reviewed,
    reviewed_labels,
)
from ricardovsky.storage import coverage
from ricardovsky.storage.experiments import digest, fingerprint
from ricardovsky.storage.splits import check_library, load, roles


def save_new(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(doc, indent=2, sort_keys=True))
        os.link(staged, path)


def summarize(doc, library):
    rows = doc["recordings"]
    check_library(doc, library)
    linked = groups(doc)
    validation = [g for g in linked if rows[g[0]]["split"] == "validation"]
    print(f"{len(linked)} independent groups, split {doc['hash']}")
    if len(validation) == 1:
        print("Warning: validation has one independent group. Add another independent recording before drawing conclusions.")
    people = {n: {p.strip().casefold() for p in r["players"]} for n, r in rows.items()}
    trained = set().union(*(people[n] for n, r in rows.items() if r["split"] == "train"))
    for split in PARTITIONS:
        selected = [n for n, r in rows.items() if r["split"] == split]
        seconds = sum(b - a for n in selected for a, b in rows[n]["reviewed"])
        players = set().union(*(people[n] for n in selected))
        apart = "" if split == "train" else f" ({sum(not people[n] & trained for n in selected)} recordings without a player of train)"
        print(f"{split}: {len(selected)} recordings, {len(players)} players{apart}, {seconds:g} reviewed seconds: {', '.join(sorted(selected))}")
        if not seconds and reviewed(doc):
            raise ValueError(f"missing reviewed intervals for {split}")


def inventory(data, library):
    saved = coverage.staged(data)
    for name, item in saved.items():
        if name in library and item["duration_s"] != library[name]["duration_s"]:
            raise ValueError(f"{name}: duration changed since review")
    return {name: {**v, "players": [f"player-{v['player_id']}"] if v["player_id"] is not None else [],
                   "session": "", "source": "", "reviewed": saved.get(name, {}).get("reviewed", []),
                   "split": None} for name, v in library.items()}


def plan(ctx, args):
    with coverage.editing(ctx.data):
        prepare(ctx, args)


def prepare(ctx, args):
    root = ctx.data.root / "splits"
    draft, frozen = root / "recordings.json", root / "frozen.json"
    with ctx.db.session(read_only=True) as session:
        library = session.videos.recordings()
    if args.init:
        if frozen.exists():
            raise ValueError("a frozen split already exists")
        rows = inventory(ctx.data, library)
        save_new(draft, rows)
        print(f"Edit {draft} with all player IDs, session, source and reviewed intervals before freezing.")
        return
    if frozen.exists():
        if args.freeze:
            raise ValueError("refusing to replace an existing frozen split")
        doc = load(ctx.data)
    else:
        rows = partition(json.loads(draft.read_text()), args.seed, args.by)
        doc = {"schema": 1, "seed": args.seed, "by": args.by, "recordings": rows}
        doc["hash"] = fingerprint(doc)
    summarize(doc, library)
    if args.freeze:
        # Before publishing, verify annotation boundaries even on the reserved clips.
        if reviewed(doc):
            with ctx.db.session(read_only=True) as session:
                select(session, doc, set(PARTITIONS))
        save_new(frozen, doc)
        print(f"Frozen -> {frozen}")


def select(session, doc, wanted):
    """The labelled videos of these partitions. Reviewed stretches limit the recordings they were declared for. A plan
    without any, or a recording added since, counts whole."""
    if doc is None:
        return session.strokes.labelled()
    rows = doc["recordings"]
    split = {n: s for n, s in roles(doc, session.videos.recordings()).items()
             if s in wanted and (n not in rows or rows[n]["reviewed"] or not reviewed(doc))}
    if wanted - {split[n] for n in split.keys() & rows.keys()}:
        raise ValueError(f"missing reviewed footage for requested partitions: {sorted(wanted)}")
    videos = session.strokes.labelled(set(split))
    for v in videos:
        row = rows.get(v["filename"])
        if row and row["reviewed"]:
            v.update(reviewed=row["reviewed"], duration_s=row["duration_s"], players=row["players"])
            v["labels"] = reviewed_labels(v["labels"], row["reviewed"])
    return [v for v in videos if v["labels"] or "reviewed" in v]


def check_weights(data, spotter, doc):
    """Avoid presenting an old all-data network as an independent evaluation."""
    if not hasattr(spotter.params, "weights"):
        return
    from ricardovsky.engines.strokes.learned import FILE

    path = Path(spotter.params.weights) if spotter.params.weights else data.models / FILE
    record = json.loads(path.with_suffix(".json").read_text())
    if record.get("split_hash") != doc["hash"] or record.get("sha256") != digest(path.read_bytes()):
        raise ValueError("use a verified stroke model trained with this frozen split: make train-strokes, then make promote-model")


def racket_partition(ctx):
    doc = load(ctx.data)
    if doc is None:
        return None, None
    with ctx.db.session(read_only=True) as session:
        split = roles(doc, session.videos.recordings())
    return {n: "val" if role == "validation" else role for n, role in split.items()}, doc["hash"]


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
