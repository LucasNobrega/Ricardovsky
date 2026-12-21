"""Opt-in temporal decoding and late fusion. Times in seconds unless explicitly frame indices."""
from itertools import pairwise

import numpy as np


def segments(n, cuts):
    edges = [0, *sorted({int(f) for f in cuts if 0 < f < n}), n]
    return pairwise(edges)


def peaks(p, gap):
    """Keep the strongest local maxima and split only at a substantial valley."""
    from scipy.signal import find_peaks

    ids = find_peaks(np.r_[0., p, 0.], distance=gap, prominence=.2)[0] - 1
    for i, j in pairwise(ids):
        valley = i + int(np.argmin(p[i:j]))
        if p[valley] < .65 * min(p[i], p[j]):
            yield valley


def decode(prob, cuts, threshold, minimum, gap):
    """Hysteresis on stroke probability with two-frame gap bridging inside each shot."""
    p = 1 - prob[:, 0]
    for start, end in segments(len(p), cuts):
        active = np.flatnonzero(p[start:end] >= max(.05, 1 - threshold - .15)) + start
        for block in np.split(active, np.flatnonzero(np.diff(active) > 3) + 1):
            if not len(block):
                continue
            a, b = int(block[0]), int(block[-1]) + 1
            edges = [a, *(a + i for i in peaks(p[a:b], gap)), b]
            for i, j in pairwise(edges):
                if j - i >= minimum and p[i:j].max() >= 1 - threshold:
                    yield i, j


def classify(prob, a, b, classes):
    scores = prob[a:b, 1:]
    w = 1 - prob[a:b, 0]
    votes = (scores * w[:, None]).sum(0)
    return classes[1 + int(votes.argmax())], float(votes.max() / max(votes.sum(), 1e-8))


def evidence(row, prob, body, fps, classes):
    """Comparable ranking score. Raw wrist speed and net probabilities have different units."""
    a = min(len(prob) - 1, max(0, round(row["start_s"] * fps)))
    b = max(a + 1, round(row["end_s"] * fps) + 1)
    kind, confidence = classify(prob, a, b, classes)
    f = min(len(body.v) - 1, round(row["contact_s"] * body.fps))
    seen = np.isfinite(body.pts[f, :, 0]).mean()
    wrist = min(1., float(np.nan_to_num(body.v[f])) / 12)
    head = np.isfinite(body.head[f, 0])
    ball = row["contact_from"] == "ball"
    strength = float(1 - prob[a:b, 0].min())
    score = .45 * strength + .2 * confidence + .1 * seen + .1 * wrist + .15 * ball
    return {**row, "type": kind, "type_from": "net", "score": round(float(score + .05 * (ball and head)), 4)}


def reconcile(rules, learned, prob, body, fps, classes, gap, cuts):
    """One vote per source per event. Prefer physically supported timing on agreement."""
    if not len(prob):
        return []
    rows = [(source, evidence(row, prob, body, fps, classes))
            for source, group in (("rules", rules), ("net", learned)) for row in group]
    ranked = sorted(rows, key=lambda pair: pair[1]["score"], reverse=True)
    out = []
    while ranked:
        source, best = ranked.pop(0)
        t = best["contact_s"]
        nearby = [(s, r) for s, r in ranked if abs(r["contact_s"] - t) < gap
                  and not any(min(t, r["contact_s"]) < cut <= max(t, r["contact_s"]) for cut in cuts)]
        ranked = [pair for pair in ranked if pair not in nearby]
        agreement = any(s != source for s, _ in nearby)
        chosen = next((r for _, r in nearby if r["contact_from"] == "ball"), best) if best["contact_from"] != "ball" else best
        score = min(1., best["score"] + .1 * agreement)
        if score >= .4:
            out.append({**chosen, "score": round(score, 4), "proposal": "both" if agreement else source})
    return sorted(out, key=lambda row: row["contact_s"])
