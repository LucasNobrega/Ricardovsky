"""The learned stroke spotter (TLD-0031) on synthetic poses: trained on sequences of two made-up swings, it finds both
in an unseen sequence, each with its type. CPU, a few seconds: python -m tests.test_learned"""
import json
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np

from ricardovsky.engines.strokes import kinematics
from ricardovsky.engines.strokes.fusion import FusionStrokeSpotter
from ricardovsky.engines.strokes.learned import (
    CLASSES,
    N_CUES,
    N_FEATURES,
    HybridStrokeSpotter,
    LearnedParams,
    LearnedStrokeSpotter,
    cues,
    features,
    inputs,
    targets,
)
from ricardovsky.engines.strokes.train import example, frame_scores, stretch, train

FPS, SWING_S = 30, 0.6
REST = {0: (0, -1.4), 1: (-0.1, -1.45), 2: (0.1, -1.45), 3: (-0.2, -1.4), 4: (0.2, -1.4), 5: (-0.4, -1), 6: (0.4, -1),
        7: (-0.5, -0.5), 8: (0.5, -0.5), 9: (-0.5, 0), 10: (0.5, 0), 11: (-0.3, 0), 12: (0.3, 0), 13: (-0.3, 0.9),
        14: (0.3, 0.9), 15: (-0.3, 1.8), 16: (0.3, 1.8)}  # a right-hander from behind, torso lengths, y down


def body(kind, u, rng):
    """The 17 joints at phase u in [0, 1] of a swing (kind None: standing), with a little noise."""
    j = {k: np.array(v, float) for k, v in REST.items()}
    if kind == "forehand":  # the racket wrist from far behind on the right, across, high, to the left
        j[10] = np.array([1.5 - 2.3 * u, -0.6 - 0.3 * np.sin(np.pi * u)])
        j[8] = (j[6] + j[10]) / 2
    elif kind == "backhand":  # both wrists together from the left to the right
        j[9] = j[10] = np.array([-1.2 + 2.4 * u, -0.5 + 0.1 * np.cos(np.pi * u)])
        j[7], j[8] = (j[5] + j[9]) / 2, (j[6] + j[10]) / 2
    return [[640 + 100 * x + rng.normal(0, 1.5), 500 + 100 * y + rng.normal(0, 1.5)] for x, y in (j[k] for k in range(17))]


def sequence(plan, rng):
    """A pose file and its labels from plan [(rest seconds, swing kind)]."""
    smooth, labels = [], []
    for rest, kind in plan:
        smooth += [body(None, 0, rng) for _ in range(round(rest * FPS))]
        start = len(smooth) / FPS
        n = round(SWING_S * FPS)
        smooth += [body(kind, i / (n - 1), rng) for i in range(n)]
        labels.append({"type": kind, "start_s": start - 0.1, "end_s": start + SWING_S + 0.1, "contact_s": None})
    smooth += [body(None, 0, rng) for _ in range(FPS)]
    return {"smooth": smooth, "fps": FPS, "width": 1280, "height": 720, "id_switches": []}, labels


def test_features():
    rng = np.random.default_rng(0)
    pose, labels = sequence([(1.0, "forehand")], rng)
    x = features(pose, "right")
    assert x.shape == (round(len(pose["smooth"]) / FPS * 25), 85) and np.isfinite(x).all()
    # zoom and place drop out: the same body twice as big and elsewhere gives the same features
    big = {**pose, "smooth": [[[2 * a + 100, 2 * b - 300] for a, b in f] for f in pose["smooth"]]}
    assert np.allclose(features(big, "right"), x, atol=1e-4)
    # a left-hander's mirror is the right-hander
    mirror = {**pose, "smooth": [[[1280 - f[k][0], f[k][1]] for k in [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
                                  for f in pose["smooth"]]}
    assert np.allclose(features(mirror, "left"), x, atol=1e-4)
    gone = {**pose, "smooth": [[None if k == 11 else pt for k, pt in enumerate(f)] for f in pose["smooth"]]}
    assert (features(gone, "right") == 0).all()  # no hip: every joint unseen (0), not a raw pixel position
    y = targets(labels, len(x))
    assert set(np.unique(y)) == {-100, 0, 2} and (y == 2).sum() > 5  # forehand = class 2; the edges ignored


def test_spotter():
    rng = np.random.default_rng(1)
    plans = [[(rng.uniform(0.8, 2.0), ["forehand", "backhand"][rng.integers(2)]) for _ in range(6)] for _ in range(24)]
    examples = [example(pose, "right", labels) for pose, labels in (sequence(plan, rng) for plan in plans)]
    net = train(examples, steps=300, batch=8, width=32)
    pose, labels = sequence([(2.0, "forehand"), (2.0, "backhand")], np.random.default_rng(99))
    held = frame_scores(net, [example(pose, "right", labels)])
    assert held["accuracy"] > 0.9, held
    found = LearnedStrokeSpotter(net=net).detect(pose, "right")
    assert [s["type"] for s in found] == ["forehand", "backhand"], found
    for s, lab in zip(found, labels):  # the contact inside the swing, at the wrist's fastest
        assert lab["start_s"] <= s["contact_s"] <= lab["end_s"], (s, lab)


def test_no_model_falls_back_to_the_rules():
    pose, _ = sequence([(2.0, "forehand")], np.random.default_rng(3))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        found = LearnedStrokeSpotter().detect(pose)
    assert seen and [{**s, "type_from": "rules"} for s in FusionStrokeSpotter().detect(pose)] == found


def test_contact_stays_in_the_core_of_the_stroke():
    """The wrist can be faster at a run's edge (the recovery, the next take-back) than at contact."""
    pose, _ = sequence([(3.0, "forehand")], np.random.default_rng(4))
    prob = np.tile(np.eye(len(CLASSES))[0], (75, 1))
    prob[25:50] = np.eye(len(CLASSES))[CLASSES.index("forehand")]
    for core, expected in ((True, 1.5), (False, 1.93)):
        spotter = LearnedStrokeSpotter(LearnedParams(core_contact=core))
        b = spotter.body(pose, "right")
        b.v = np.zeros(len(b.v))
        b.v[45], b.v[58] = 6, 9
        (s,) = spotter.proposals(b, prob, None)
        assert abs(s["contact_s"] - expected) < .01, s


def test_score_doubts_the_type_too():
    """Surely a stroke, but torn between two types: not a confident forehand."""
    pose, _ = sequence([(3.0, "forehand")], np.random.default_rng(4))
    prob = np.tile(np.eye(len(CLASSES))[0], (75, 1))
    prob[25:50, [0, CLASSES.index("forehand"), CLASSES.index("backhand")]] = .1, .5, .4
    spotter = LearnedStrokeSpotter()
    (s,) = spotter.proposals(spotter.body(pose, "right"), prob, None)
    assert (s["type"], s["score"]) == ("forehand", .5), s


def test_unseen_strokes_are_not_taught():
    pose, labels = sequence([(1.0, "forehand")], np.random.default_rng(0))
    a, e = round((labels[0]["start_s"] + .3) * FPS), round((labels[0]["end_s"] - .3) * FPS)
    pose["smooth"][a:e] = [[None] * 17] * (e - a)
    x, y = example(pose, "right", labels)
    unseen = x.reshape(-1, 17, 5)[..., 2].sum(1) == 0
    assert unseen.any() and (y[unseen] == -100).all() and (y > 0).any()


def test_stretch():
    """A swing played 4 times slower: the same positions, a quarter of the motion, four times the frames."""
    rng = np.random.default_rng(3)
    pose, labels = sequence([(1.0, "forehand")], rng)
    x = features(pose, "right")
    y = targets(labels, len(x))
    same, _ = stretch(x, y, 1.0)
    assert np.allclose(same, x, atol=1e-5)
    slow, ys = stretch(x, y, 4.0)
    assert len(slow) == 4 * len(x) and (ys == 2).sum() >= 4 * (y == 2).sum() - 4
    f, g = x.reshape(len(x), 17, 5), slow.reshape(len(slow), 17, 5)
    t = np.arange(1, len(x) - 1) * (len(slow) - 1) / (len(x) - 1)  # where each source frame lands
    # to the nearest output frame: off by up to 1/8 of a source frame, and the wrist moves up to 1.3 torso lengths in one
    assert np.allclose(g[np.round(t).astype(int), :, :2], f[1:-1, :, :2], atol=0.1)
    moving = np.abs(f[1:, :, 3:]).sum() / (len(x) - 1), np.abs(g[1:, :, 3:]).sum() / (len(slow) - 1)
    assert abs(moving[1] / moving[0] - 0.25) < 0.05, moving  # motion per frame: a quarter
    # a hole stays a hole: an unseen joint is 0, 0, unseen
    x[10:12, :5] = 0
    assert (stretch(x, y, 4.0)[0][40:44, :5] == 0).all()


def test_hybrid():
    """Fusion's strokes, the net's type; fusion's type without weights."""
    import torch

    from tests.test_strokes import forehand_swing
    from tests.test_strokes import pose as doc

    class Slice(torch.nn.Module):  # a net that says backhand_slice everywhere
        def forward(self, x):
            out = torch.zeros(1, len(CLASSES), x.shape[2])
            out[0, CLASSES.index("backhand_slice")] = 5
            return out

    pose = doc(forehand_swing())
    fusion = FusionStrokeSpotter().detect(pose)
    assert [s["type"] for s in fusion] == ["forehand"], fusion
    got = HybridStrokeSpotter(net=Slice()).detect(pose)
    assert [(s["type"], s["type_from"]) for s in got] == [("backhand_slice", "net")], got
    assert [s["contact_s"] for s in got] == [s["contact_s"] for s in fusion]
    assert [(s["type"], s["type_from"]) for s in HybridStrokeSpotter().detect(pose)] == [("forehand", "rules")]


def test_turn():
    """--turn: a right-hander filmed from the front reads as the same swing filmed from behind; from behind nothing
    changes, also in a video shorter than the 8 s window."""
    rng = np.random.default_rng(3)
    for plan in ([(1.0, "forehand")], [(3.0, "forehand"), (3.0, "backhand"), (3.0, "forehand")]):
        pose, _ = sequence(plan, rng)
        front = {**pose, "smooth": [[[1280 - a, b] for a, b in f] for f in pose["smooth"]]}  # the joints keep their names
        behind, x = features(pose, "right"), features(front, "right")
        assert kinematics.facing(x).all() and not kinematics.facing(behind).any() and not np.allclose(x, behind, atol=1e-4)
        spotter = LearnedStrokeSpotter()
        for p in (pose, front):
            assert np.allclose(inputs(spotter, p, "right", None, {"turn": True}), behind, atol=1e-4)
        assert np.array_equal(inputs(spotter, front, "right", None, {}), x)  # off: as filmed
        more = {"turn": True, "racket": True, "robust": True}  # robust's two quality columns are not a joint
        both = [inputs(spotter, p, "right", None, more) for p in (pose, front)]
        assert both[0].shape == (len(x), N_FEATURES + 7) and np.allclose(*[b[:, :N_FEATURES + 2] for b in both], atol=1e-4)


def test_cues():
    """The rules' when as input (TLD-0033 step 2): a peak at fusion's contact, no ball, the wrist speed; stretched
    k times slower, the speed k times smaller; a net trained with them reads them when it detects."""
    from tests.test_strokes import forehand_swing
    from tests.test_strokes import pose as doc

    pose = doc(forehand_swing())
    rules = FusionStrokeSpotter()
    c = cues(rules, pose, "right")
    contact = rules.detect(pose)[0]["contact_s"]
    assert c.shape == (len(features(pose, "right")), N_CUES) and np.isfinite(c).all()
    assert abs(c[:, 0].argmax() / 25 - contact) <= 0.04 and c[:, 0].max() > 0.9 and not c[:, 1].any(), (c[:, 0].argmax(), contact)
    assert c[:, 2].max() > 0.5  # a swing: several torso lengths per second
    x = np.concatenate([features(pose, "right"), c], axis=1)
    slow, _ = stretch(x, np.zeros(len(x), np.int64), 2.0)
    assert slow.shape == (2 * len(x), N_FEATURES + N_CUES)
    assert abs(slow[:, -1].max() - c[:, 2].max() / 2) < 0.05 and abs(slow[:, N_FEATURES].max() - c[:, 0].max()) < 0.05

    rng = np.random.default_rng(5)
    seqs = [sequence([(1.0, "forehand"), (1.0, "backhand")], rng) for _ in range(4)]
    net = train([example(p, "right", lab, cues(rules, p, "right")) for p, lab in seqs], steps=30, batch=4, width=16)
    assert net[0].in_channels == N_FEATURES + N_CUES
    LearnedStrokeSpotter(net=net).detect(seqs[0][0], "right")  # runs on pose + cues


def test_check():
    """make check-strokes (TLD-0039) end to end on a temporary library: whole videos held out, an untracked one skipped,
    a second run in place of the first unless it is the best, the labels untouched."""
    data = Path(tempfile.mkdtemp())
    os.environ["RICARDOVSKY_PATHS_DATA"], os.environ["RICARDOVSKY_CONFIG"] = str(data), str(data / "none.toml")
    from ricardovsky.app import App
    from ricardovsky.worker import check

    videos = [{"labels": [0] * n} for n in (9, 5, 5, 1, 1)]
    groups = check.folds(videos, 2)
    assert sorted(i for f in groups for i in f) == [0, 1, 2, 3, 4]  # each video held out exactly once
    assert max(sum(len(videos[i]["labels"]) for i in f) for f in groups) <= 11  # 21 labels, shared evenly
    assert len(check.folds(videos[:2])) == 2  # fewer videos than folds: no empty one

    assert check.untracked({"fps": 10, "smooth": [None] * 6 + [[[1, 2]]] * 5 + [[None]] * 4 + [[[1, 2]]] + [[]] * 5}) == [[0, .6], [1.6, 2.1]]

    app, rng = App.get(), np.random.default_rng(3)
    app.db.migrate()
    app.data.pose_path("x").parent.mkdir(parents=True, exist_ok=True)
    with app.db.session() as s:
        for name in ("a.mp4", "b.mp4", "blank.mp4"):
            pose, labels = sequence([(1.0, "forehand"), (1.0, "backhand")], rng)
            if name == "blank.mp4":
                pose["smooth"] = [None] * len(pose["smooth"])
            app.data.pose_path(name).write_text(json.dumps(pose))
            truth = s.strokes.add_manual_set(s.videos.add(name, (FPS, len(pose["smooth"]) / FPS, 1280, 720)), "Manual")
            for lab in labels:
                s.strokes.add(truth, lab)

    def sets():
        with app.db.session() as s:
            return {v["filename"]: s.strokes.sets(v["id"]) for v in s.videos.all()}

    check.run(app, steps=2)
    first = sets()
    assert {n: [x["source"] for x in rows] for n, rows in first.items()} == {
        "a.mp4": ["auto", "manual"], "b.mp4": ["auto", "manual"], "blank.mp4": ["manual"]}
    with app.db.session() as s:
        s.strokes.clear_best(first["a.mp4"][0]["video_id"])
        s.strokes.update_set(first["a.mp4"][0]["id"], {"is_best": True, "name": "Kept"})
    videos = [{"id": first[n][0]["video_id"], "filename": n} for n in ("a.mp4", "b.mp4")]
    check.save(app, videos, {"a.mp4": ([], []), "b.mp4": ([], [])})
    second = sets()
    assert [x["name"] for x in second["a.mp4"]][1:] == ["Kept", "Manual"] and len(second["b.mp4"]) == 2
    assert second["b.mp4"][0]["stroke_count"] == 0 and second["b.mp4"][1] == first["b.mp4"][1]


if __name__ == "__main__":
    test_check()
    test_cues()
    test_features()
    test_no_model_falls_back_to_the_rules()
    test_contact_stays_in_the_core_of_the_stroke()
    test_score_doubts_the_type_too()
    test_unseen_strokes_are_not_taught()
    test_stretch()
    test_turn()
    test_hybrid()
    test_spotter()
    print("test_learned: ok")
