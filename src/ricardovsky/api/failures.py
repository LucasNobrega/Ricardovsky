"""Where the held-out check (make check-strokes) fails, by video, player, camera and stroke type (TLD-0047). The pairs
are the evaluation's, and every table holds every stroke once, so each adds up to the scores of eval-strokes."""
import json
from collections import Counter

from ricardovsky.api.review import disagreements, overlap
from ricardovsky.domain.matching import AS_CLASS
from ricardovsky.domain.splits import reviewed

ENOUGH = 30  # labelled strokes: with fewer, a recall is known to ±18 points at best (95%)
GROUPS = {  # table: (video, stroke type) -> the group's name, in parts; None: not filled in
    "video": lambda v, t: [v["filename"]],
    "player": lambda v, t: [v["player"]],
    "camera": lambda v, t: [v["camera"]],
    "viewpoint": lambda v, t: [v["viewpoint"]],
    "type": lambda v, t: [t],
    "camera_type": lambda v, t: [v["camera"], t],
}


def why(label, labels, detected, untracked):
    """Why the label was missed: nobody followed for most of it, or one detection over it and another label ("merged")."""
    if sum(max(0, overlap(label, {"start_s": a, "end_s": b})) for a, b in untracked) > (label["end_s"] - label["start_s"]) / 2:
        return "no_player"

    def covers(d, x):
        return d["start_s"] <= (x["start_s"] + x["end_s"]) / 2 <= d["end_s"]

    return "merged" if any(covers(d, label) and sum(covers(d, x) for x in labels) > 1 for d in detected) else "other"


def outcomes(labels, detected, untracked=()):
    """[(right, type, timing, missed or extra; the label's class; the detection's; why)]. An extra over a stroke already
    found is "split": two detections of one stroke."""
    def kind_of(x):
        return x and AS_CLASS.get(x["type"], x["type"])

    found = disagreements(labels, detected)
    failed = {lab["id"] for _, _, lab in found if lab}
    out = [("right", kind_of(x), kind_of(x), "") for x in labels if x["id"] not in failed]
    for kind, d, lab in found:
        cause = why(lab, labels, detected, untracked) if kind == "missed" else ""
        if kind == "extra" and any(overlap(d, x) > 0 for x in labels):
            cause = "split"
        out.append((kind, kind_of(lab), kind_of(d), cause))
    return out


def table(rows, by):
    """One line per group, the lowest F1 first and the groups too small to judge last. A label counts in its own group,
    a detection in the group of the type it names. Right: the right moment and the right type."""
    groups = {}

    def group(video, t):
        return groups.setdefault(tuple(by(video, t)), {"n": Counter(), "videos": set(), "confused": Counter()})

    for video, (kind, label, named, cause) in rows:
        if label:
            g = group(video, label)
            g["n"].update(["labels", kind, cause])
            g["videos"].add(video["id"])
            if kind == "type":
                g["confused"][label, named] += 1
        if named:
            group(video, named)["n"].update(["detections"] + ["extra", cause] * (kind == "extra"))
    out = []
    for name, g in groups.items():
        n = g["n"]
        out.append({"name": name, "videos": len(g["videos"]),
                    **{k: n[k] for k in ("labels", "detections", "right", "type", "timing", "missed", "extra", "merged", "no_player", "split")},
                    "precision": n["right"] / n["detections"] if n["detections"] else None,
                    "recall": n["right"] / n["labels"] if n["labels"] else None,
                    "f1": 2 * n["right"] / (n["labels"] + n["detections"]),
                    "confused": [[*pair, k] for pair, k in g["confused"].most_common()],
                    # one video says how that video goes, not how its player or camera does
                    "small": n["labels"] < ENOUGH or (by is not GROUPS["video"] and len(g["videos"]) < 2)})
    return sorted(out, key=lambda g: (g["small"], g["f1"]))


def stroke_failures(session, plan, videos):
    """{checked: when, total, groups: {table: lines}, unchecked: [filename]}, or None before the first make check-strokes.
    videos: the inventory, without the final test. With a frozen split only its reviewed footage counts, when it says which."""
    known, rows, checked = {v["id"]: v for v in videos}, [], {}
    for r in session.reviews.videos():
        if r["id"] not in known:
            continue
        v, checked[r["id"]] = known[r["id"]], r["checked_at"]
        labels, detected = session.reviews.strokes(r["truth"]), session.reviews.strokes(r["checked"])
        # as in training: a plan without reviewed stretches, or a recording added since the freeze, counts whole
        spec = plan["recordings"].get(v["filename"]) if reviewed(plan) else None
        for a, b in spec["reviewed"] if spec else [(float("-inf"), float("inf"))]:
            rows += [(v, o) for o in outcomes([x for x in labels if a <= x["start_s"] and x["end_s"] <= b],
                                              [d for d in detected if a <= d["contact_s"] < b], json.loads(r["untracked"] or "[]"))]
    if not checked:
        return None
    return {"checked": max(checked.values()), "enough": ENOUGH, "total": next(iter(table(rows, lambda v, t: ["all"])), None),
            "groups": {k: table(rows, by) for k, by in GROUPS.items()},
            "unchecked": [v["filename"] for v in videos if v["total"] and v["id"] not in checked]}
