"""Scoring predicted strokes against hand labels (TLD-0010): per video, lists of strokes in, a markdown report out.
Stage 1 fits nothing, so each video is already held out; the per-video rows are the leave-one-video-out view."""
from ricardovsky.engines.strokes.base import TYPES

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


class StrokeEvaluator:
    """videos: [{name, fps, labels: [{type, start_s, contact_s, end_s}], pred: a spotter's output}] -> report()."""

    def __init__(self, videos):
        self.skipped = sum(lab["contact_s"] is None for v in videos for lab in v["labels"])
        for v in videos:
            typed = [{**lab, "type": AS_CLASS.get(lab["type"], lab["type"])} for lab in v["labels"]]
            v["labels"] = [lab for lab in typed if lab["contact_s"] is not None]
            v["spans"] = [lab for lab in typed if lab["contact_s"] is None]  # live labels (TLD-0030): start and end only
        self.videos = videos
        self.pairs = [(v, v["pred"][i], v["labels"][j]) for v in videos for i, j in match(v["pred"], v["labels"], 0.15)]

    def report(self):
        """Markdown: the data, contact detection per video and tolerance, classification, start and end errors."""
        return "\n".join(self.data() + self.contacts() + self.classification() + self.timing() + self.spans()) + "\n"

    def data(self):
        counts = {t: sum(lab["type"] == t for v in self.videos for lab in v["labels"]) for t in TYPES}
        pred = [p for v in self.videos for p in v["pred"]]
        return ["## Data", "",
                (f"{len(self.videos)} videos, {sum(counts.values())} labelled contacts ({self.skipped} labels without a "
                 f"contact skipped), {len(pred)} predicted, the contact of "
                 f"{sum(p.get('contact_from') == 'ball' for p in pred)} of them from the ball (TLD-0016)."), "",
                "| Class | Labels |", "|---|---|", *[f"| {t} | {n} |" for t, n in counts.items()], ""]

    def timed(self):
        """The videos with labelled contacts: only they are scored on contacts. A video labelled live only (no contact)
        is scored in spans(); its predictions would count as false contacts here."""
        return [v for v in self.videos if v["labels"]]

    def contacts(self):
        lines = ["## Contact detection", "", "| Video | Tolerance | P | R | F1 | Mean timing error | Pairs |",
                 "|---|---|---|---|---|---|---|"]
        timed = self.timed()
        for name, rows in [*((v["name"], [v]) for v in timed), ("**all**", timed)]:
            for tol_name, tol in TOLERANCES:
                lines.append(self.contact_row(name, rows, tol_name, tol))
        return [*lines, ""]

    @staticmethod
    def contact_row(name, rows, tol_name, tol):
        tp = n_pred = n_true = 0
        err = []
        for v in rows:
            pairs = match(v["pred"], v["labels"], tol(v["fps"]))
            tp, n_pred, n_true = tp + len(pairs), n_pred + len(v["pred"]), n_true + len(v["labels"])
            err += [abs(v["pred"][i]["contact_s"] - v["labels"][j]["contact_s"]) for i, j in pairs]
        p, r, f = prf(tp, n_pred, n_true)
        mae = f"{1000 * sum(err) / len(err):.0f} ms" if err else "—"
        return f"| {name} | {tol_name} | {p:.2f} | {r:.2f} | {f:.2f} | {mae} | {tp} |"

    def classification(self):
        conf = {(a, b): 0 for a in TYPES for b in TYPES}  # (label, predicted)
        for _, p, lab in self.pairs:
            conf[lab["type"], p["type"]] += 1
        lines = ["## Classification (contacts matched at ±0.15 s)", "", "| Class | P | R | F1 | Labels |", "|---|---|---|---|---|"]
        f1s = []
        for t in TYPES:
            tp, n_pred, n_true = conf[t, t], sum(conf[a, t] for a in TYPES), sum(conf[t, b] for b in TYPES)
            p, r, f = prf(tp, n_pred, n_true)
            if n_true:
                f1s.append(f)
            lines.append(f"| {t} | {p:.2f} | {r:.2f} | {f:.2f} | {n_true} |")
        macro = sum(f1s) / len(f1s) if f1s else 0.0
        e2e = prf(sum(conf[t, t] for t in TYPES), sum(len(v["pred"]) for v in self.timed()),
                  sum(len(v["labels"]) for v in self.timed()))[2]
        return [*lines, "", (f"Macro-F1 over the {len(f1s)} classes with labels: {macro:.2f}. "
                             f"End to end (right time and right class): F1 {e2e:.2f}."), "",
                "Confusion matrix (rows: label, columns: predicted):", "",
                "| | " + " | ".join(TYPES) + " |", "|---" * (len(TYPES) + 1) + "|",
                *[f"| {a} | " + " | ".join(str(conf[a, b]) for b in TYPES) + " |" for a in TYPES], ""]

    def spans(self):
        """Labels without a contact (live labelling, TLD-0030), on the videos that have them: a prediction counts when
        its contact falls inside the label. The other videos' predictions are not counted here."""
        rows = [v for v in self.videos if v["spans"]]
        if not rows:
            return []
        lines = ["", "## Live labels (no contact): the predicted contact inside the label", "",
                 ("Each video's predictions are scored against its live labels only, so a video labelled in part counts "
                  "its unlabelled strokes as extra."), "", "| Video | P | R | F1 | Same type | Labels |", "|---|---|---|---|---|---|"]
        total = [0, 0, 0, 0]
        for v in rows:
            pairs = inside(v["pred"], v["spans"])
            same = sum(v["pred"][i]["type"] == v["spans"][j]["type"] for i, j in pairs)
            p, r, f = prf(len(pairs), len(v["pred"]), len(v["spans"]))
            lines.append(f"| {v['name']} | {p:.2f} | {r:.2f} | {f:.2f} | {same}/{len(pairs)} | {len(v['spans'])} |")
            total = [a + b for a, b in zip(total, (len(pairs), len(v["pred"]), len(v["spans"]), same))]
        p, r, f = prf(*total[:3])
        return [*lines, f"| **all** | {p:.2f} | {r:.2f} | {f:.2f} | {total[3]}/{total[0]} | {total[2]} |"]

    def timing(self):
        lines = ["## Start and end (matched contacts, no bar)", "", "| Group | Start error | End error | Pairs |", "|---|---|---|---|"]
        for group, keep in [("serve", lambda t: t == "serve"), ("other strokes", lambda t: t != "serve")]:
            g = [(p, lab) for _, p, lab in self.pairs if keep(lab["type"])]
            if g:
                s = sum(abs(p["start_s"] - lab["start_s"]) for p, lab in g) / len(g)
                e = sum(abs(p["end_s"] - lab["end_s"]) for p, lab in g) / len(g)
                lines.append(f"| {group} | {s:.2f} s | {e:.2f} s | {len(g)} |")
        return lines


def inside(pred, spans):
    """One-to-one pairs (pred index, span index): the prediction's contact inside the label's start to end, the span
    whose middle is nearest first."""
    pairs = sorted((abs(p["contact_s"] - (lab["start_s"] + lab["end_s"]) / 2), i, j) for i, p in enumerate(pred)
                   for j, lab in enumerate(spans) if lab["start_s"] <= p["contact_s"] <= lab["end_s"])
    used_p, used_l, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_l:
            used_p.add(i)
            used_l.add(j)
            out.append((i, j))
    return out


def evaluate(videos):
    """The report of StrokeEvaluator(videos)."""
    return StrokeEvaluator(videos).report()
