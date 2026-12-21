"""One-to-one stroke scoring inside explicitly reviewed intervals (TLD-0037)."""
from statistics import median

from ricardovsky.domain.splits import ranges, reviewed_labels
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


def windows(video):
    intervals = video.get("reviewed")
    if intervals is None:  # legacy clips without a review log
        yield video
        return
    for a, b in ranges(intervals, video["duration_s"]):
        yield {**video, "name": f"{video['name']} [{a:g}, {b:g})",
               "pred": [p for p in video["pred"] if a <= p["contact_s"] < b],
               "labels": reviewed_labels(video["labels"], [(a, b)])}


def allocate(v):
    """Reserve timed matches first. Assign every remaining prediction to one denominator, including duplicates."""
    typed = [{**lab, "type": AS_CLASS.get(lab["type"], lab["type"])} for lab in v["labels"]]
    labels = [lab for lab in typed if lab["contact_s"] is not None]
    spans = [lab for lab in typed if lab["contact_s"] is None]
    reserved = {i for i, _ in match(v["pred"], labels, 0.15)}
    timed, live = [], []
    for i, p in enumerate(v["pred"]):
        in_span = any(s["start_s"] <= p["contact_s"] <= s["end_s"] for s in spans)
        if i not in reserved and spans and (not labels or in_span):
            live.append(p)
        else:
            timed.append(p)
    return {**v, "pred": timed, "labels": labels, "spans": spans, "live": live}


class StrokeEvaluator:
    """One row per reviewed window, so matches never cross a gap. Input records remain reusable."""

    def __init__(self, videos):
        self.count = len(videos)
        self.inference = sum(v.get("inference_s", 0) for v in videos)
        self.seconds = sum(b - a for v in videos for a, b in (v.get("reviewed") or []))
        self.unscoped = sum(v.get("reviewed") is None for v in videos)
        self.videos = [allocate(w) for video in videos for w in windows(video)]
        self.skipped = sum(len(v["spans"]) for v in self.videos)
        self.pairs = [(v, v["pred"][i], v["labels"][j]) for v in self.videos for i, j in match(v["pred"], v["labels"], 0.15)]
        self.confusion = {a: dict.fromkeys(TYPES, 0) for a in TYPES}
        for _, p, lab in self.pairs:
            self.confusion[lab["type"]][p["type"]] += 1
        self.live_pairs = [(v, v["live"][i], v["spans"][j]) for v in self.videos for i, j in inside(v["live"], v["spans"])]
        self.predicted = sum(len(v["pred"]) + len(v["live"]) for v in self.videos)
        self.ignored = sum(len(v["pred"]) for v in videos) - self.predicted

    def diagnostics(self):
        totals = self.overall()
        grid = {a: row.copy() for a, row in self.confusion.items()}
        for _, p, lab in self.live_pairs:
            grid[lab["type"]][p["type"]] += 1
        errors = [abs(p["contact_s"] - lab["contact_s"]) for _, p, lab in self.pairs]
        spreads = [p["contact_spread_s"] for v in self.videos for p in v["pred"] + v["live"] if "contact_spread_s" in p]
        rate = (self.predicted - totals["matches"]) * 60 / self.seconds if self.seconds and not self.unscoped else None
        return {**totals, "all_confusion": grid, "inference_s": self.inference or None,
                "ball_contacts_with_spread": len(spreads), "median_candidate_spread_s": median(spreads) if spreads else None,
                "timed_matches": len(errors), "median_matched_error_ms": median(errors) * 1000 if errors else None,
                "false_positives_per_reviewed_minute": rate}

    def overall(self):
        labels = sum(len(v["labels"]) for v in self.videos) + self.skipped
        pairs = self.pairs + self.live_pairs
        correct = sum(p["type"] == lab["type"] for _, p, lab in pairs)
        precision, recall, f1 = prf(len(pairs), self.predicted, labels)
        return {"timed_confusion": self.confusion, "labels": labels, "predictions": self.predicted, "outside": self.ignored,
                "matches": len(pairs), "correct_type": correct, "precision": precision, "recall": recall, "f1": f1,
                "joint_f1": prf(correct, self.predicted, labels)[2]}

    def report(self):
        """Markdown: the data, contact detection per video and tolerance, classification, start and end errors."""
        return "\n".join(self.data() + self.contacts() + self.classification() + self.timing() + self.spans()) + "\n"

    def data(self):
        counts = {t: sum(lab["type"] == t for v in self.videos for lab in v["labels"]) for t in TYPES}
        pred = [p for v in self.videos for p in v["pred"] + v["live"]]
        totals = self.overall()
        scope = (f"Coverage unknown for {self.unscoped} videos. Assuming full coverage." if self.unscoped else
                 f"{self.ignored} predictions outside reviewed intervals excluded.")
        frames = [abs(p["contact_s"] - lab["contact_s"]) * v["fps"] for v, p, lab in self.pairs]
        error = f"{sum(frames) / len(frames):.2f} frames" if frames else "unavailable"
        return ["## Data", "",
                (f"{self.count} videos, {sum(counts.values())} labelled contacts, {self.skipped} live labels, "
                 f"{len(pred)} predicted, the contact of "
                 f"{sum(p.get('contact_from') == 'ball' for p in pred)} of them from the ball (TLD-0016)."), "",
                scope, "", f"Mean absolute timing error on matched contacts at ±150 ms: {error}.", "",
                (f"All events (±150 ms or inside live interval): {totals['matches']} matches, "
                 f"{totals['correct_type']} with the right type. Precision {totals['precision']:.3f}, "
                 f"recall {totals['recall']:.3f}, F1 {totals['f1']:.3f}, joint F1 {totals['joint_f1']:.3f}."), "",
                "| Class | Labels |", "|---|---|", *[f"| {t} | {n} |" for t, n in counts.items()], ""]

    def timed(self):
        """The videos with labelled contacts: only they are scored on contacts. A video labelled live only (no contact)
        is scored in spans(); its predictions would count as false contacts here."""
        return [v for v in self.videos if v["labels"] or not v["spans"]]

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
        conf = self.confusion
        lines = ["## Classification (contacts matched at ±0.15 s)", "", "| Class | P | R | F1 | Labels |", "|---|---|---|---|---|"]
        f1s = []
        for t in TYPES:
            tp, n_pred, n_true = conf[t][t], sum(conf[a][t] for a in TYPES), sum(conf[t][b] for b in TYPES)
            p, r, f = prf(tp, n_pred, n_true)
            if n_true:
                f1s.append(f)
            lines.append(f"| {t} | {p:.2f} | {r:.2f} | {f:.2f} | {n_true} |")
        macro = sum(f1s) / len(f1s) if f1s else 0.0
        e2e = prf(sum(conf[t][t] for t in TYPES), sum(len(v["pred"]) for v in self.timed()),
                  sum(len(v["labels"]) for v in self.timed()))[2]
        return [*lines, "", (f"Macro-F1 over the {len(f1s)} classes with labels: {macro:.2f}. "
                             f"End to end (right time and right class): F1 {e2e:.2f}."), "",
                "Confusion matrix (rows: label, columns: predicted):", "",
                "| | " + " | ".join(TYPES) + " |", "|---" * (len(TYPES) + 1) + "|",
                *[f"| {a} | " + " | ".join(str(conf[a][b]) for b in TYPES) + " |" for a in TYPES], ""]

    def spans(self):
        """Labels without a contact (live labelling, TLD-0030), on the videos that have them: a prediction counts when
        its contact falls inside the label. The other videos' predictions are not counted here."""
        rows = [v for v in self.videos if v["spans"]]
        if not rows:
            return []
        lines = ["", "## Live labels (no contact): the predicted contact inside the label", "",
                 "Timed matches take priority. Each prediction counts once.", "",
                 "| Video | P | R | F1 | Same type | Labels |", "|---|---|---|---|---|---|"]
        total = [0, 0, 0, 0]
        for v in rows:
            pairs = inside(v["live"], v["spans"])
            same = sum(v["live"][i]["type"] == v["spans"][j]["type"] for i, j in pairs)
            p, r, f = prf(len(pairs), len(v["live"]), len(v["spans"]))
            lines.append(f"| {v['name']} | {p:.2f} | {r:.2f} | {f:.2f} | {same}/{len(pairs)} | {len(v['spans'])} |")
            total = [a + b for a, b in zip(total, (len(pairs), len(v["live"]), len(v["spans"]), same))]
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
