"""Scoring predicted strokes against hand labels (TLD-0010): per video, lists of strokes in, a markdown report out.
Stage 1 fits nothing, so each video is already held out; the per-video rows are the leave-one-video-out view."""
from ricardovsky.engines.strokes.detect import TYPES

AS_CLASS = {"forehand_volley": "unknown", "backhand_volley": "unknown", "overhead": "unknown"}  # labelling-only types
TOLERANCES = [("±0.15 s", lambda fps: 0.15), ("±0.10 s", lambda fps: 0.10), ("±2 frames", lambda fps: 2 / fps)]


def match(pred, labels, tol):
    """One-to-one pairs (pred index, label index) of contacts within tol, nearest first."""
    pairs = sorted((abs(p["contact_s"] - lab["contact_s"]), i, j)
                   for i, p in enumerate(pred) for j, lab in enumerate(labels) if abs(p["contact_s"] - lab["contact_s"]) <= tol)
    used_p, used_l, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_l:
            used_p.add(i)
            used_l.add(j)
            out.append((i, j))
    return out


def prf(tp, n_pred, n_true):
    p, r = (tp / n_pred if n_pred else 0.0), (tp / n_true if n_true else 0.0)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def evaluate(videos):
    """videos: [{name, fps, labels: [{type, start_s, contact_s, end_s}], pred: detect() output}] -> report (markdown)."""
    lines, skipped = [], 0
    for v in videos:
        skipped += sum(lab["contact_s"] is None for lab in v["labels"])
        v["labels"] = [{**lab, "type": AS_CLASS.get(lab["type"], lab["type"])} for lab in v["labels"] if lab["contact_s"] is not None]
    counts = {t: sum(lab["type"] == t for v in videos for lab in v["labels"]) for t in TYPES}
    lines += ["## Data", "",
              (f"{len(videos)} videos, {sum(counts.values())} labelled contacts ({skipped} labels without a contact skipped), "
               f"{sum(len(v['pred']) for v in videos)} predicted."), "",
              "| Class | Labels |", "|---|---|", *[f"| {t} | {n} |" for t, n in counts.items()], ""]

    lines += ["## Contact detection", "", "| Video | Tolerance | P | R | F1 | Mean timing error | Pairs |", "|---|---|---|---|---|---|---|"]
    for name, rows in [*((v["name"], [v]) for v in videos), ("**all**", videos)]:
        for tol_name, tol in TOLERANCES:
            tp = n_pred = n_true = 0
            err = []
            for v in rows:
                pairs = match(v["pred"], v["labels"], tol(v["fps"]))
                tp, n_pred, n_true = tp + len(pairs), n_pred + len(v["pred"]), n_true + len(v["labels"])
                err += [abs(v["pred"][i]["contact_s"] - v["labels"][j]["contact_s"]) for i, j in pairs]
            p, r, f = prf(tp, n_pred, n_true)
            mae = f"{1000 * sum(err) / len(err):.0f} ms" if err else "—"
            lines.append(f"| {name} | {tol_name} | {p:.2f} | {r:.2f} | {f:.2f} | {mae} | {tp} |")
    lines.append("")

    pairs = [(v, v["pred"][i], v["labels"][j]) for v in videos for i, j in match(v["pred"], v["labels"], 0.15)]
    conf = {(a, b): 0 for a in TYPES for b in TYPES}  # (label, predicted)
    for _, p, lab in pairs:
        conf[lab["type"], p["type"]] += 1
    lines += ["## Classification (contacts matched at ±0.15 s)", "", "| Class | P | R | F1 | Labels |", "|---|---|---|---|---|"]
    f1s = []
    for t in TYPES:
        tp, n_pred, n_true = conf[t, t], sum(conf[a, t] for a in TYPES), sum(conf[t, b] for b in TYPES)
        p, r, f = prf(tp, n_pred, n_true)
        if n_true:
            f1s.append(f)
        lines.append(f"| {t} | {p:.2f} | {r:.2f} | {f:.2f} | {n_true} |")
    macro = sum(f1s) / len(f1s) if f1s else 0.0
    right = sum(conf[t, t] for t in TYPES)
    e2e = prf(right, sum(len(v["pred"]) for v in videos), sum(len(v["labels"]) for v in videos))[2]
    lines += ["", (f"Macro-F1 over the {len(f1s)} classes with labels: {macro:.2f}. "
                   f"End to end (right time and right class): F1 {e2e:.2f}."), "",
              "Confusion matrix (rows: label, columns: predicted):", "",
              "| | " + " | ".join(TYPES) + " |", "|---" * (len(TYPES) + 1) + "|",
              *[f"| {a} | " + " | ".join(str(conf[a, b]) for b in TYPES) + " |" for a in TYPES], ""]

    lines += ["## Start and end (matched contacts, no bar)", "", "| Group | Start error | End error | Pairs |", "|---|---|---|---|"]
    for group, keep in [("serve", lambda t: t == "serve"), ("other strokes", lambda t: t != "serve")]:
        g = [(p, lab) for _, p, lab in pairs if keep(lab["type"])]
        if g:
            s = sum(abs(p["start_s"] - lab["start_s"]) for p, lab in g) / len(g)
            e = sum(abs(p["end_s"] - lab["end_s"]) for p, lab in g) / len(g)
            lines.append(f"| {group} | {s:.2f} s | {e:.2f} s | {len(g)} |")
    return "\n".join(lines) + "\n"
