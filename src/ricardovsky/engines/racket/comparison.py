"""Common-support diagnostics for the isolated swing benchmark."""
import math
import resource
import sys
from collections import defaultdict
from statistics import median

import numpy as np

from ricardovsky.engines.racket.benchmark import Score, boundaries, target
from ricardovsky.engines.racket.track import TOP

METHODS = ("held", "joint", "rigid", "body")


def typical(values):
    return median(values) if values else None


def stats(values):
    return {"n": len(values), "median": typical(values),
            "p90": float(np.percentile(values, 90)) if values else None}


def tip(row):
    return row["kp"][TOP][:2] if row and row["kp"][TOP] else None


def targets(clip, labels):
    result = {}
    for f, objects in labels.items():
        if objects and (i := target(clip, f, objects)) is not None:
            obj = objects[i]
            point = obj["points"][TOP]
            if point and point[2] == 2:
                x, y, r, b = obj["box"]
                result[f] = (point[:2], .1 * max(r-x, b-y))
    return result


class Comparison:
    def __init__(self, clip, labels, contacts, identities):
        self.contacts = contacts
        self.identities = identities or {}
        self.clip, self.labels = clip, labels
        self.targets = targets(clip, labels)
        self.values = defaultdict(lambda: {name: defaultdict(list) for name in METHODS})
        self.replay = None

    def collect(self, group, output, frames, *, replay=False):
        if replay:
            self.replay = output
        rows = self.values[group]
        for f in frames:
            errors = {}
            for name in METHODS:
                score = Score()
                score.add(self.clip, self.labels, output[name], [f])
                errors[name] = score.errors
                if f in self.targets:
                    self.clean(rows[name], output["raw"][f], output[name][f], f)
            for key in errors["held"]:
                if all(errors[name][key] for name in METHODS):
                    for name in METHODS:
                        rows[name][key].extend(errors[name][key])
        self.timing(group, output, frames, rows)

    def timing(self, group, output, frames, rows):
        if group != "natural":
            for name in METHODS:
                rows[name]["contact"].extend(contact_offsets(self.clip, output[name], self.contacts, frames))
        if group.isdigit():
            self.recovery(rows, output, frames.stop)

    def recovery(self, rows, output, end):
        stop = min(edge for edge in boundaries(self.clip) if edge >= end)
        for name in METHODS:
            rows[name]["attempts"].append(end)
            for f in range(end, stop):
                if f in self.targets and (p := tip(output[name][f])):
                    truth, threshold = self.targets[f]
                    if math.dist(p, truth) <= threshold:
                        rows[name]["recovery"].append(f - end)
                        break

    def clean(self, row, raw, prediction, f):
        truth, threshold = self.targets[f]
        before, after = tip(raw), tip(prediction)
        error = math.dist(after, truth) if after else None
        if before and math.dist(before, truth) <= threshold:
            row["clean"].append(f)
            if after:
                row["change_px"].append(math.dist(before, after))
            if error is None or error > threshold:
                row["lost"].append(f)
        if after and "uncertainty_px" in prediction:
            u = prediction["uncertainty_px"][TOP]
            row["support"].append((u, error))

    def report(self):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        people = {f: person for start, end, person in self.clip.get("people") or []
                  for f in range(start, end+1)}
        checked = self.identities.keys() & people.keys()
        wrong = sum(people[f] != self.identities[f] for f in checked)
        return {"paired": {g: {name: summarise(r) for name, r in rows.items()} for g, rows in self.values.items()},
                "replay": self.replay, "wrong_player_frames": wrong if checked else None, "reviewed_player_frames": len(checked),
                "peak_rss_mb": peak / (1024**2 if sys.platform == "darwin" else 1024)}


def contact_offsets(clip, track, contacts, frames):
    """Absolute timing offset of peak tip speed from a manual contact, in video ms."""
    times = clip["seconds"]
    for stroke in contacts:
        contact = stroke["contact_s"]
        if contact is None or round(contact * clip["fps"]) not in frames:
            continue
        a = max(i for i in boundaries(clip) if i <= round(contact * clip["fps"]))
        b = min(i for i in boundaries(clip) if i > round(contact * clip["fps"]))
        speeds = {}
        for i in range(a+1, b):
            if not stroke["start_s"] <= times[i-1] < times[i] <= stroke["end_s"]:
                continue
            before, after = tip(track[i-1]), tip(track[i])
            if before and after:
                speeds[i] = math.dist(before, after) / (times[i] - times[i-1])
        if len(speeds) >= 3 and max(speeds.values()) - min(speeds.values()) > 1e-6:
            peak = max(speeds, key=speeds.get)
            yield abs(times[peak] - contact) * 1000


def summarise(row):
    bins = defaultdict(list)
    for u, error in row["support"]:
        bins["<5" if u < 5 else "5-15" if u < 15 else ">=15"].append(error)
    return {**{k: stats(row[k]) for k in ("tip_px", "centre_px", "shaft_deg", "change_px")},
            "contacts": len(row["contact"]), "clean": len(row["clean"]), "lost": len(row["lost"]), "contact_ms": typical(row["contact"]),
            "recovery_frames": typical(row["recovery"]), "recovered": len(row["recovery"]),
            "attempts": len(row["attempts"]), "uncertainty": {k: stats(v) for k, v in bins.items()}}
