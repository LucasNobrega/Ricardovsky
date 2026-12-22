"""Which detected stroke is which label (TLD-0037): one definition for the scores and the review queue (TLD-0039)."""

AS_CLASS = {"forehand_volley": "unknown", "backhand_volley": "unknown", "overhead": "unknown"}  # labelling-only types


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


def pairs(pred, labels):
    """[(prediction, label)] matched one to one: by contact within 0.15 s, or inside a label without a contact. The
    label's type is the class the model is scored on."""
    v = allocate({"pred": pred, "labels": labels})
    return ([(v["pred"][i], v["labels"][j]) for i, j in match(v["pred"], v["labels"], 0.15)]
            + [(v["live"][i], v["spans"][j]) for i, j in inside(v["live"], v["spans"])])
