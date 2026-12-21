"""Aggregate inventory checks and allowlisted metrics from previous holdout reports."""
import json
import re

from ricardovsky.domain.splits import PARTITIONS, components


def racket_export(ctx, plan):
    path = ctx.data.root / "datasets" / "racket-own" / "manifest.json"
    if not path.is_file():
        return {"state": "missing"}
    try:
        doc = json.loads(path.read_text())
        if doc.get("split_hash") != (plan["hash"] if plan else None):
            return {"state": "stale"}
        groups = {"train": [], "val": [], "test": []}
        for name, row in doc["videos"].items():
            role = row["split"]
            if plan and plan["recordings"][name]["split"] != ("validation" if role == "val" else role):
                return {"state": "stale"}
            if row["frames"] > 0:
                groups[role].append(row)
        totals = {role: {"videos": len(rows), "frames": sum(r["frames"] for r in rows),
                         "objects": sum(r["objects"] for r in rows)} for role, rows in groups.items() if role != "test"}
        return {"state": "ready", "test_videos": len(groups["test"]), "counts": totals,
                "minimum": ctx.settings.labelling.min_test_rackets,
                "largest": max((row["objects"] for row in groups["val"]), default=0)}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"state": "invalid"}


def diagnostics(ctx, plan, videos):
    out = {"racket": racket_export(ctx, plan)}
    if plan:
        rows = plan["recordings"]
        groups = [rows[group[0]]["split"] for group in components(rows)]
        out["groups"] = {role: groups.count(role) for role in PARTITIONS}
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
