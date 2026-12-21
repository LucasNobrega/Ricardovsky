"""Extra supervision and sampling, restricted by the worker to reviewed train recordings."""
import numpy as np

from ricardovsky.engines.strokes.learned import FPS, predict


def contacts(labels, n):
    """Only timed strokes supervise contact. Allow one tick of annotation jitter."""
    y = np.full(n, -100, dtype=np.int64)
    for row in labels:
        if row.get("contact_s") is not None:
            a = max(0, round(row["start_s"] * FPS))
            b = min(n, round(row["end_s"] * FPS) + 1)
            c = round(row["contact_s"] * FPS)
            y[a:b] = 0
            y[max(a, c - 1):min(b, c + 2)] = 1
    return y


def classes(y):
    return y if y.ndim == 1 else y[:, 0]


def objective(raw, target, weighted, hard):
    import torch
    import torch.nn.functional as F

    from ricardovsky.engines.strokes.temporal import logits

    multi = target.ndim == 3
    y = target[:, :, 0] if multi else target
    scores = logits(raw, multi)
    loss = weighted(scores, y)
    if hard:
        # Online hard-negative mining. Cap the contribution of reviewed background.
        bg = y == 0
        if bg.any():
            errors = -scores.log_softmax(1)[:, 0][bg]
            loss = loss + .25 * errors.topk(max(1, len(errors) // 10)).values.mean()
    if multi:
        mask = y >= 0
        loss = loss + .5 * F.binary_cross_entropy_with_logits(raw[:, 0][mask], (y[mask] > 0).float())
        t = target[:, :, 1]
        valid = t >= 0
        if valid.any():
            loss = loss + F.binary_cross_entropy_with_logits(raw[:, -1][valid], t[valid].float(),
                                                              pos_weight=torch.tensor(5.))
    return loss


def calibrate(net, examples, validation=None):
    """Temperature scaling on a disjoint train group. Never fit to the evaluation partition."""
    from scipy.special import logsumexp

    rows = [(predict(net, x), classes(y)) for x, y in examples]
    y = np.concatenate([labels for _, labels in rows])
    logp = np.log(np.maximum(np.concatenate([p for p, _ in rows])[y >= 0], 1e-12)).astype(float)
    y = y[y >= 0]
    if not (np.any(y == 0) and np.any(y > 0)):
        raise ValueError("calibration needs both reviewed background and strokes")

    def nll(t):
        z = logp / t
        return float((logsumexp(z, axis=1) - z[np.arange(len(y)), y]).mean())

    t = float(min(np.geomspace(.25, 4, 41), key=nll))
    result = {"temperature": t, "frames": len(y), "nll_before": nll(1.), "nll_after": nll(t)}
    if validation:
        result["validation_nll_before"] = validation_nll(net, validation)
    net.options["temperature"] = t
    if validation:
        result["validation_nll_after"] = validation_nll(net, validation)
    return result


def validation_nll(net, examples):
    errors = []
    for x, y in examples:
        labels = classes(y)
        ids = np.flatnonzero(labels >= 0)
        errors.append(-np.log(np.maximum(predict(net, x)[ids, labels[ids]], 1e-12)))
    return float(np.concatenate(errors).mean())


def priorities(net, examples, origins, limit=100):
    """Rank separated one-second review candidates by uncertainty or disagreement with annotations."""
    queue = []
    for (x, y), (name, start) in zip(examples, origins, strict=True):
        p = predict(net, x)
        labels = classes(y)
        for a in range(0, len(x), FPS):
            ids = a + np.flatnonzero(labels[a:a+FPS] >= 0)
            if not len(ids):
                continue
            error = 1 - p[ids, labels[ids]]
            uncertainty = 1 - p[ids].max(1)
            scores = (error + uncertainty) / 2
            j = int(scores.argmax())
            i = int(ids[j])
            queue.append({"video": name, "time_s": (start + i) / FPS, "priority": float(scores[j]),
                          "reason": "disagreement" if p[i].argmax() != labels[i] else "uncertain"})
    selected = []
    for row in sorted(queue, key=lambda r: -r["priority"]):
        if all(r["video"] != row["video"] or abs(r["time_s"] - row["time_s"]) >= 1 for r in selected):
            selected.append(row)
        if len(selected) == limit:
            break
    return selected
