"""Racket tracking scored on RacketVision's test clips (TLD-0028), for make eval-racket: any tracker against the labels.

cache(): the detector and the pose pipeline on every frame of each clip, once (GPU), into a cache dir, with the clip's
labelled rackets. score(): on every labelled frame whose racket the near player holds (its handle nearest their racket
wrist, within 1.5 forearms), PCK@0.1 of the racket's longer side (as train.Pck) for:
  detections  the selector's choice per frame (the tracker's input);
  tracked     the tracker's output;
  filled      the tracker with the detections hidden on each labelled frame (and `wide` frames each side): the fill
              where the detector missed. Numpy only."""
import json
from pathlib import Path

import numpy as np

from ricardovsky.engines.racket.train import KEYPOINTS, RACKET

ARMS = {"right": (8, 10), "left": (7, 9)}  # COCO elbow, wrist
HEAD = [0, 1, 3, 4]  # top, bottom, left, right


def labels(rv):
    """{clip: {frame: [{bbox [x, y, w, h], kp [x, y, v] x 5 flat}]}} from RacketVision's test split."""
    coco = json.loads((Path(rv) / "info" / "test_coco.json").read_text())
    ims, out = {im["id"]: im for im in coco["images"]}, {}
    for a in coco["annotations"]:
        if a["category_id"] == RACKET:
            match, _, rally, name = ims[a["image_id"]]["file_name"].split("/")
            out.setdefault(f"{match}_{rally}", {}).setdefault(int(Path(name).stem), []).append(
                {"bbox": a["bbox"], "kp": a["keypoints"]})
    return out


def cache(rv, out, pose, detector, weights, log=print, selector=None):
    """Each labelled clip's detections and pose into out/<clip>.json, skipping the ones already there."""
    out.mkdir(parents=True, exist_ok=True)
    gt = labels(rv)
    for i, clip in enumerate(sorted(gt)):
        dst = out / f"{clip}.json"
        if dst.exists():
            continue
        video = str(Path(rv) / "videos" / f"{clip}.mp4")
        doc, *_ = pose.run(video)
        dets = detector.detect(video, weights, pose=doc["smooth"], selector=selector)
        dst.write_text(json.dumps({"fps": doc["fps"], "smooth": doc["smooth"], "id_switches": doc["id_switches"],
                                   "dets": dets, "gt": gt[clip]}))
        log(f"{i + 1}/{len(gt)} {clip}: {len(dets)} frames")


def forearm(joints, hand):
    e, w = ARMS[hand]
    if not joints or not joints[w] or not joints[e]:
        return None, None
    return np.array(joints[w], float), float(np.hypot(*np.subtract(joints[w], joints[e])))


def hand_of(dets, smooth):
    """The wrist that has a detected handle within a forearm more often (RacketVision names no hand)."""
    votes = dict.fromkeys(ARMS, 0)
    for rs, j in zip(dets, smooth):
        for hand in ARMS:
            w, fa = forearm(j, hand)
            if w is not None and rs:
                votes[hand] += min(np.hypot(*(np.array(k[2][:2]) - w)) for _, k in rs) <= fa
    return max(votes, key=votes.get)


def held_label(gts, joints, hand):
    """The labelled racket the player holds in this frame, or None."""
    w, fa = forearm(joints, hand)
    if w is None:
        return None
    g = min(gts, key=lambda g: np.hypot(g["kp"][6] - w[0], g["kp"][7] - w[1]))
    return g if g["kp"][8] > 0 and np.hypot(g["kp"][6] - w[0], g["kp"][7] - w[1]) <= 1.5 * fa else None


def score(clips, selector, tracker, wide=0):
    """A markdown report over the cached clips [{fps, smooth, id_switches, dets, gt}]."""
    right, seen, found, frames = {}, np.zeros(5), {}, 0
    for c in clips:
        n = len(c["dets"])
        sm = c["smooth"][:n] + [None] * (n - len(c["smooth"]))
        hand = hand_of(c["dets"], sm)
        near = [selector.near(rs, sm[f], hand) for f, rs in enumerate(c["dets"])]
        targets = {f: g for f, gs in c["gt"].items() if int(f) < n and (g := held_label(gs, sm[int(f)], hand))}
        targets = {int(f): g for f, g in targets.items()}
        hidden = {f + o for f in targets for o in range(-wide, wide + 1)}
        rows = {"detections": [r and r[1] for r in near],
                "tracked": [o and o["kp"] for o in tracker.track(near, sm, hand, c["fps"], c["id_switches"])],
                "filled": [o and o["kp"] for o in tracker.track([None if f in hidden else r for f, r in enumerate(near)],
                                                                sm, hand, c["fps"], c["id_switches"])]}
        for f, g in targets.items():
            frames += 1
            gk = np.array(g["kp"], float).reshape(5, 3)
            vis = gk[:, 2] > 0
            seen += vis
            for name, kps in rows.items():
                right.setdefault(name, np.zeros(5))
                found.setdefault(name, 0)
                if kps[f]:
                    found[name] += 1
                    d = np.hypot(*(np.array(kps[f], float)[:, :2] - gk[:, :2]).T)
                    right[name] += (d <= 0.1 * max(g["bbox"][2:])) & vis
    lines = [(f"{frames} labelled frames of {len(clips)} clips with the player's racket in hand; filled: the detections "
              f"hidden on each of them and {wide} frame(s) each side."), "",
             "| | racket shown | PCK@0.1 | head | " + " | ".join(KEYPOINTS) + " |", "|---" * (4 + len(KEYPOINTS)) + "|"]
    for name, ok in right.items():
        per = ok / np.maximum(seen, 1)
        lines.append(f"| {name} | {found[name] / max(frames, 1):.0%} | {ok.sum() / max(seen.sum(), 1):.3f} | "
                     f"{ok[HEAD].sum() / max(seen[HEAD].sum(), 1):.3f} | " + " | ".join(f"{v:.2f}" for v in per) + " |")
    return "\n".join(lines)
