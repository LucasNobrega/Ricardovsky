"""make check-strokes (TLD-0039): every labelled video read by a net that never trained on it, saved as an automatic set
for the Review page. The active model learned from these labels, so it repeats their mistakes. CPU only."""
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import groupby

from ricardovsky.app import App
from ricardovsky.domain.movement import the_players
from ricardovsky.engines.strokes import learned
from ricardovsky.engines.strokes import train as training
from ricardovsky.engines.strokes.relative import dominant_hand
from ricardovsky.worker import experiments
from ricardovsky.worker import splits as plans

FOLDS = 4
GAP_S = 0.5  # a shorter stretch without the player hides no whole stroke


def folds(videos, k=FOLDS):
    """[[index]]: whole videos, the most labelled first into the lightest fold, so each net loses as few labels."""
    out, load = [[] for _ in range(k)], [0] * k
    for i in sorted(range(len(videos)), key=lambda i: -len(videos[i]["labels"])):
        j = load.index(min(load))
        out[j].append(i)
        load[j] += len(videos[i]["labels"])
    return [f for f in out if f]


def examples(v):
    """The video's training sequences, or None when nobody is tracked in it: a check would call every label missed."""
    app = App.get()
    if not app.data.pose_path(v["filename"]).is_file():
        return None
    pose, objects, _ = experiments.inputs(app.data, v["filename"], True)
    if not any(any(joints or []) for joints in pose["smooth"]):
        return None
    hand = dominant_hand(v["hand"], objects)
    x = learned.inputs(app.engines("strokes", spotter="learned")["spotter"], pose, hand, objects, {})
    if "reviewed" in v:
        return training.reviewed_examples(pose, hand, v["labels"], v["reviewed"], encoded=x)
    ex = training.example(pose, hand, v["labels"], encoded=x)
    return [ex] if ex else []


def untracked(pose):
    """[[start_s, end_s]] where the pose file has no player: a stroke in there cannot be found (TLD-0047)."""
    out, f = [], 0
    for seen, frames in groupby(pose["smooth"], key=lambda joints: any(joints or [])):
        n = len(list(frames))
        if not seen and n / pose["fps"] >= GAP_S:
            out.append([round(f / pose["fps"], 2), round((f + n) / pose["fps"], 2)])
        f += n
    return out


def fold(n, train, held, steps):
    """{filename: (strokes, untracked())} of the held-out videos, by a net trained on the others."""
    import torch

    torch.set_num_threads(1)  # the folds run side by side
    app, spotter = App.get(), App.get().engines("strokes", spotter="learned")["spotter"]
    spotter.net = training.train(train, steps=steps, log=lambda m: print(f"model {n + 1}: {m}", flush=True))
    out = {}
    for v in held:
        pose, objects, _ = experiments.inputs(app.data, v["filename"], True)
        pred = experiments.prediction(spotter, v, pose, objects, v["shots"])["pred"]
        if v["person"] is not None and pose.get("people"):
            pred, _ = the_players(pred, pose["people"], v["person"], pose["fps"])
        out[v["filename"]] = pred, untracked(pose)
    return out


def run(app, steps=3000):
    videos, _ = experiments.library(app, plans.load(app.data))  # never the final test
    with app.db.session(read_only=True) as s:
        for v in videos:
            v["id"] = s.videos.by_filename(v["filename"])[0]
            v["person"] = s.videos.get(v["id"])["player_person"]
    workers = max(1, min(FOLDS, (os.cpu_count() or 1) - 1))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:  # torch does not survive a fork
        sequences = list(pool.map(examples, videos))
        for v, seq in zip(videos, sequences):
            if seq is None:
                print(f"skipped, nobody tracked: {v['filename']}")
        usable = [(v, seq) for v, seq in zip(videos, sequences) if seq is not None]
        groups = folds([v for v, _ in usable])
        if len(groups) < 2:
            raise ValueError("a held-out check needs at least two labelled videos with a pose file")
        jobs = [pool.submit(fold, n, [ex for i, (_, seq) in enumerate(usable) if i not in held for ex in seq],
                            [usable[i][0] for i in held], steps) for n, held in enumerate(groups)]
        found = {name: pred for job in jobs for name, pred in job.result().items()}
    save(app, [v for v, _ in usable], found)
    print(f"{sum(len(pred) for pred, _ in found.values())} strokes in {len(found)} videos. Open the Review page, or"
          " Analytics > Experiments for the failures by video, player, camera and type.")


def save(app, videos, found):
    """One set per video, all together; the last check's sets go, unless one was made the best."""
    params = {"check": True, "spotter": "learned", **asdict(app.engines("strokes", spotter="learned")["spotter"].params)}
    name = f"Held-out check {time.strftime('%Y-%m-%d %H:%M:%S')}"
    with app.db.session() as s:
        for v in videos:
            for old in s.strokes.sets(v["id"]):
                if (old["params"] or {}).get("check") and not old["is_best"]:
                    s.strokes.delete_set(old["id"])
            pred, gaps = found[v["filename"]]
            s.strokes.add_auto_set(v["id"], name, {**params, "untracked": gaps}, pred)
