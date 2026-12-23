"""Read-only dataset and experiment summaries (TLD-0038). No media scan, engine imports or job submission."""
import math
import re
from itertools import islice

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from ricardovsky.api.diagnostics import diagnostics, feedback, legacy_videos
from ricardovsky.api.failures import stroke_failures
from ricardovsky.app import App
from ricardovsky.domain.splits import PARTITIONS
from ricardovsky.storage import coverage, splits
from ricardovsky.storage.experiments import ExperimentReader, fingerprint

router = APIRouter()
LIMIT = 50
METHODS = ("learned", "hybrid", "fusion")
CLASSES = ("serve", "forehand", "backhand", "forehand_slice", "backhand_slice", "unknown")


def composition(rows):
    out = {}
    for role in PARTITIONS:
        group = [r for r in rows.values() if r["split"] == role]
        players = {p.strip().casefold() for r in group for p in r["players"]}
        out[role] = {"videos": len(group), "players": len(players),
                     "reviewed": sum(b - a for r in group for a, b in r["reviewed"])}
    return out


def inventory(session, plan, staged):
    rows = plan["recordings"] if plan else {}
    allowed = {n for n, r in rows.items() if r["split"] != "test"} if plan else None
    videos = {}
    for r in session.strokes.inventory(allowed):
        name = r["filename"]
        spec = rows.get(name) or staged.get(name)
        if r["id"] not in videos:
            videos[r["id"]] = {
                **{k: r[k] for k in ("id", "filename", "camera", "viewpoint", "recording", "slowdown", "duration_s", "fps", "hand", "player_id", "player")},
                "split": spec.get("split") if spec else None,
                "reviewed": sum(b - a for a, b in spec["reviewed"]) if spec else None,
                "counts": {}, "timed": 0, "total": 0, "racket_frames": 0,
            }
        video = videos[r["id"]]
        if r["type"]:
            video["counts"][r["type"]] = r["n"]
            video["timed"] += r["timed"]
            video["total"] += r["n"]
    for r in session.labels.stats("racket"):
        if r["video_id"] in videos:
            videos[r["video_id"]]["racket_frames"] = r["done"] + r["empty"]
    return list(videos.values())


def number(n):
    return n if type(n) in (int, float) and math.isfinite(n) else None


def event_scores(metrics):
    fields = ("precision", "recall", "f1", "joint_f1", "matches", "correct_type", "labels", "predictions", "outside")
    out = {k: number(metrics.get(k)) for k in fields}
    for key, target in (("timed_confusion", "matrix"), ("all_confusion", "all_matrix")):
        matrix = metrics.get(key)
        if matrix is not None:
            out[target] = [[number(matrix[a][b]) for b in CLASSES] for a in CLASSES]
    return out


def summary(record):
    """Allowlist: no paths, input or test filenames, traceback text or raw model parameters."""
    item = {"id": record["run_id"], "status": record["status"]}
    if item["status"] != "completed":
        return item
    split = "validation" if record.get("split_hash") else "test"
    scores = record.get(split, {})
    item.update(steps=number(record.get("steps")), seed=number(record.get("seed")), cues=bool(record.get("cues")),
                speed=number(record.get("speed")), train=number(record.get("train", {}).get("accuracy")),
                accuracy=number(scores.get("accuracy")), frames=number(scores.get("frames")),
                scope=("validation" if split == "validation" else "exploratory") if scores else "training only",
                f1={k: number(scores.get("f1", {}).get(k)) for k in ("none", *CLASSES)},
                events={k: event_scores(v) for k, v in record.get("events", {}).items() if k in METHODS})
    if scores and record.get("datasets", {}).get(split) and record.get("protocol"):
        item["comparison"] = fingerprint([record.get("split_hash"), record["datasets"][split], record["protocol"]])
    return item


def legacy_tables(text):
    """Extract only the fixed six-class numeric table from TLD-0036 reports, never return arbitrary Markdown."""
    tables = {}
    header = "| | " + " | ".join(CLASSES) + " |"
    for section in re.split(r"^# ", text, flags=re.MULTILINE)[1:]:
        heading, _, body = section.partition("\n")
        name = heading.split(" ")[0]
        if name not in METHODS or heading != f"{name} on the held-out videos":
            continue
        rows = body.partition(header + "\n")[2].splitlines()[1:1 + len(CLASSES)]
        cells = [[part.strip() for part in line.strip("|").split("|")] for line in rows]
        if [r[0] for r in cells] != list(CLASSES):
            continue
        if all(len(r) == len(CLASSES) + 1 and all(x.isdecimal() and len(x) < 10 for x in r[1:]) for r in cells):
            tables[name] = [[int(x) for x in r[1:]] for r in cells]
    return tables


def details(item, record, reader, visible):
    if item.get("scope") not in ("validation", "exploratory"):
        return
    role = "validation" if item["scope"] == "validation" else "test"
    allowed = visible.intersection(record.get("videos", {}).get(role, []))
    events = item["events"]
    for key, event in events.items():
        saved = record["events"][key].get("videos", {})
        event["videos"] = [{"name": name, **event_scores(saved[name])} for name in sorted(allowed.intersection(saved))]
    if any(v["videos"] for v in events.values()):
        return
    report = reader.legacy_report(record)
    for name, grid in legacy_tables(report).items():
        events.setdefault(name, {}).setdefault("matrix", grid)
    for name, rows in legacy_videos(report, METHODS, allowed).items():
        events.setdefault(name, {})["videos"] = rows


def runs(data, plan, videos):
    visible = {v["filename"] for v in videos if v["split"] in (None, "validation")}
    reader = ExperimentReader(data, "strokes", "strokes-tcn.pt")
    active = reader.active_id()
    items = []
    for record in islice(reader.records(), LIMIT):
        try:
            if record.get("split_hash") != (plan["hash"] if plan else None):
                continue
            item = summary(record)
            details(item, record, reader, visible)
        except (KeyError, TypeError, AttributeError, ValueError, OverflowError):
            item = {"id": record["run_id"], "status": "unreadable"}
        items.append({**item, "active": item["id"] == active})
    return items


def snapshot(ctx):
    try:
        plan = splits.load(ctx.data)
        with ctx.db.session(read_only=True) as session:
            library = session.videos.recordings()
            if plan:
                splits.check_library(plan["recordings"], library)
            videos = inventory(session, plan, {} if plan else coverage.staged(ctx.data))
            feedback(session, videos)
            failures = stroke_failures(session, plan, videos)
    except (ValueError, TypeError, KeyError, OSError):
        # Never show the whole library as a fallback for a broken partition.
        draft = ctx.data.root / "splits" / "recordings.json"
        state = "draft" if draft.exists() and not (draft.parent / "frozen.json").exists() else "invalid"
        return {"state": state}
    return {"state": "frozen" if plan else "exploratory", "library": len(library),
            "partitions": composition(plan["recordings"]) if plan else None,
            "videos": videos, "diagnostics": diagnostics(ctx, plan, videos), "stroke_failures": failures,
            "runs": runs(ctx.data, plan, videos), "classes": CLASSES, "limit": LIMIT}


@router.get("/api/analytics")
def analytics():
    return JSONResponse(snapshot(App.get()), headers={"Cache-Control": "no-store"})
