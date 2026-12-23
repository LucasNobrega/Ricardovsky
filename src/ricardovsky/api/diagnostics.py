"""Aggregate inventory checks and allowlisted metrics from previous holdout reports."""
import json
import re

from ricardovsky.domain.splits import PARTITIONS, groups


def racket_export(ctx, plan):
    path = ctx.data.root / "datasets" / "racket-own" / "manifest.json"
    if not path.is_file():
        return {"state": "missing"}
    try:
        doc = json.loads(path.read_text())
        if doc.get("split_hash") != (plan["hash"] if plan else None):
            return {"state": "stale"}
        split = {n: r["split"] for n, r in plan["recordings"].items()} if plan else {}
        videos = {"train": [], "val": [], "test": []}
        for name, row in doc["videos"].items():
            role = row["split"]
            if plan and split.get(name, "train") != ("validation" if role == "val" else role):  # new ones train
                return {"state": "stale"}
            if row["frames"] > 0:
                videos[role].append(row)
        totals = {role: {"videos": len(rows), "frames": sum(r["frames"] for r in rows),
                         "objects": sum(r["objects"] for r in rows)} for role, rows in videos.items() if role != "test"}
        return {"state": "ready", "test_videos": len(videos["test"]), "counts": totals,
                "minimum": ctx.settings.labelling.min_test_rackets,
                "largest": max((row["objects"] for row in videos["val"]), default=0)}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"state": "invalid"}


def diagnostics(ctx, plan, videos):
    out = {"racket": racket_export(ctx, plan), "failures": racket_results(ctx, plan)}
    if plan:
        found = [plan["recordings"][group[0]]["split"] for group in groups(plan)]
        out["groups"] = {role: found.count(role) for role in PARTITIONS}
        out["coverage"] = {}
        for role in ("train", "validation"):
            pool = [v for v in videos if v["split"] == role]
            out["coverage"][role] = {"duration": sum(v["duration_s"] for v in pool),
                                     "reviewed_videos": sum(v["reviewed"] > 0 for v in pool),
                                     "manual": sum(v["total"] for v in pool)}
    return out


def legacy_row(cells):
    """Old reports give rounded P/R and F1 separately for timed and live events. Never infer missing counts."""
    if len(cells) == 7 and cells[1] == "±0.15 s":
        scope, values, counts = "Timed", cells[2:5], [cells[6]]
    elif len(cells) == 6 and cells[4].count("/") == 1:
        scope, values, counts = "Live", cells[1:4], [*reversed(cells[4].split("/")), cells[5]]
    else:
        return None
    if not all(re.fullmatch(r"(?:0\.\d{2}|1\.00)", x) for x in values):
        return None
    if not all(re.fullmatch("[0-9]{1,9}", x) for x in counts):
        return None
    return {"name": cells[0], "scope": scope, **dict(zip(("precision", "recall", "f1"), map(float, values))),
            **dict(zip(("matches", "correct_type", "labels"), map(int, counts)))}


def legacy_videos(text, methods, allowed):
    result = {}
    for chunk in re.split(r"^# ", text, flags=re.MULTILINE)[1:]:
        heading, _, body = chunk.partition("\n")
        method = heading.split(" ")[0]
        if method not in methods or heading != f"{method} on the held-out videos":
            continue
        for line in body.splitlines():
            cells = [c.strip() for c in line.strip("|").split("|")]
            if cells[0] in allowed and (row := legacy_row(cells)):
                result.setdefault(method, []).append(row)
    return result


def buckets(rows):
    out = {}
    for key in ("small", "medium", "large", "visible", "hidden", "low", "mid", "high"):
        pair = rows.get(key)
        if isinstance(pair, list) and len(pair) == 2 and all(type(n) is int for n in pair) and 0 <= pair[0] <= pair[1]:
            out[key] = pair
    return out


def racket_results(ctx, plan):
    path = ctx.data.models / "racket-validation.json"
    if not path.is_file():
        return {}
    try:
        record = json.loads(path.read_text())
        if record["split_hash"] != (plan["hash"] if plan else None):
            return {}
        results = {}
        for name in ("racketvision", "own"):
            if name == "own":
                manifest = json.loads((ctx.data.root / "datasets/racket-own/manifest.json").read_text())
                if not record["export"] or record["export"] != manifest["hash"] or manifest.get("split_hash") != record["split_hash"]:
                    continue
            for model in ("candidate", "baseline"):
                rows = (record.get(model) or {}).get(name, {}).get("breakdown", {})
                if rows:
                    results.setdefault(name, {})[model] = buckets(rows)
        return results
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        return {}


def feedback(session, videos):
    pool = {v["filename"]: v for v in videos if v["split"] in (None, "train")}
    for row in session.strokes.corrections(pool):
        pool[row["filename"]].setdefault("feedback", []).append(
            {k: row[k] for k in ("action", "original", "revised", "n")})
