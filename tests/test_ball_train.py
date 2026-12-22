"""Training a narrower ball net with a teacher (TLD-0045), end to end on synthetic clips and tiny nets, no GPU:
python -m tests.test_ball_train"""
import contextlib
import io
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from ricardovsky.engines.ball import evaluate, train
from ricardovsky.engines.ball.tracknet import H, TrackNetParams, TrackNetV3Detector, W
from ricardovsky.engines.ball.tracknet_model import TrackNetV3

TMP = Path(tempfile.mkdtemp())
FRAMES = 24


def ball_at(clip, f):
    return 60 + 14 * f + 40 * clip, 80 + 5 * f + 20 * clip


def make_set(rv):
    """Three clips of a ball flying over a noisy court, labelled every 2nd frame (the
    validation clip every 6th), hidden at the end: one per split."""
    rng = np.random.default_rng(0)
    for k, split in enumerate(("train", "val", "test")):
        match = f"match{k}"
        (rv / "info").mkdir(parents=True, exist_ok=True)
        (rv / "videos").mkdir(exist_ok=True)
        (rv / "all" / match / "csv").mkdir(parents=True)
        (rv / "info" / f"{split}.json").write_text(json.dumps([[match, "000"]]))
        court = cv2.GaussianBlur(rng.integers(40, 140, (H, W, 3), np.uint8), (0, 0), 5)
        out, rows = cv2.VideoWriter(str(rv / "videos" / f"{match}_000.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H)), []
        for f in range(FRAMES):
            frame, seen = court.copy(), f < FRAMES - 4
            if seen:
                cv2.circle(frame, ball_at(k, f), 4, (60, 250, 230), -1)
            out.write(frame)
            if f % (6 if split == "val" else 2) == 1:
                rows.append(f"{f},{int(seen)},{ball_at(k, f)[0] if seen else 0},{ball_at(k, f)[1] if seen else 0}")
        out.release()
        (rv / "all" / match / "csv" / "000_ball.csv").write_text("\n".join(["Frame,Visibility,X,Y", *rows]) + "\n")


def test_score():
    r = evaluate.score([((10, 10), (12, 13)), ((10, 10), (15, 10)), (None, (1, 1)), ((3, 3), None), (None, None)])
    assert (r["right"], r["answers"], r["visible"]) == (1, 3, 3) and abs(r["f1"] - 1 / 3) < 1e-9, r
    assert evaluate.halfway({4: (100, 50), 6: (110, 60)}, 5, 25) == (105, 55)
    assert evaluate.halfway({4: (100, 50)}, 5, 25) is None and evaluate.halfway({4: (0, 50), 6: (500, 60)}, 5, 25) is None


def test_augment_keeps_the_ball():
    """Whatever the change, the ball is where the changed label says and still stands out from the court."""
    rng = np.random.default_rng(1)
    for ball in [(0, 0), (W - 1, H - 1), (3, 150), (256, 144), *zip(rng.integers(0, W, 60), rng.integers(0, H, 60))]:
        ball = tuple(map(int, ball))
        image = np.full((H, W, 3), (90, 110, 60), np.uint8)
        cv2.circle(image, ball, 3, (90, 250, 220), -1)
        (seen,), (want,) = train.augment([image], [train.label_map(ball)], ball, rng)
        y, x = np.unravel_index(want.argmax(), want.shape)
        assert want.max() > 0.9 and int(seen[y, x, 1]) - int(np.median(seen[..., 1])) > 60, (ball, want.max(), seen[y, x])


def test_loss_is_lowest_at_the_target():
    want = torch.tensor([0.0, 0.3, 1.0]).reshape(1, 1, 3)
    at = lambda p: train.loss(torch.logit(torch.tensor(p)).reshape(1, 1, 3), want).item()
    assert at([1e-6, 0.3, 1 - 1e-6]) < 1e-6 < min(at([0.2, 0.3, 1 - 1e-6]), at([1e-6, 0.5, 1 - 1e-6]), at([1e-6, 0.3, 0.8]))


def test_slim_starts_from_the_teacher():
    """At the teacher's own width it is the teacher: every channel taken, each fed by the ones that fed it. Narrower, it
    keeps the channels that say "ball", few and weak: without them its answers stop at the predictor's bias, under 0.5."""
    torch.manual_seed(0)
    teacher, same = TrackNetV3(4).eval(), TrackNetV3(4).eval()
    train.slim(same, {k: v.to(train.DEV) for k, v in teacher.state_dict().items()})
    x = torch.rand(1, 15, 32, 48)
    assert torch.equal(same(x), teacher(x))
    state = teacher.state_dict()
    state["predictor.weight"][-1], state["predictor.weight"][-1, 2] = -0.2, 0.1
    state["up_block_3.conv_2.bn.weight"][2] = 0.5
    half = TrackNetV3(2)
    train.slim(half, {k: v.to(train.DEV) for k, v in state.items()})
    assert sorted(half.predictor.weight[-1].flatten().tolist())[1] > 0, half.predictor.weight[-1]


def test_train_then_detect():
    """A few minutes of the real run in seconds: prepare, learn, go on after a cut, load in the app's detector, score."""
    rv, runs = TMP / "rv", TMP / "runs"
    make_set(rv)
    torch.manual_seed(0)
    teacher = TMP / "teacher.pt"
    blank = TrackNetV3(8)
    torch.nn.init.constant_(blank.predictor.bias, -4.6)  # "1 % ball" everywhere, not 50 %: empties 147,000 pixels sooner
    torch.save(blank.state_dict(), teacher)  # untrained: it finds no ball, so only the labels teach
    args = ["--rv", rv, "--cache", TMP / "cache", "--out", runs, "--teacher", teacher, "--width", 6, "--batch", 2, "--workers", 0, "--lr", 0.01]
    args = [str(a) for a in args]
    first = train.train(train.arguments([*args, "--epochs", "4"]))
    assert first[-1]["loss_labels"] < first[0]["loss_labels"] / 2, first
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        more = train.train(train.arguments([*args, "--epochs", "5"]))
    assert len(more) == 5 and more[:4] == first and "going on after epoch 4" in said.getvalue(), said.getvalue()
    record = json.loads((runs / "ball-tracknet-d6.json").read_text())
    assert record["width"] == 6 and record["validation"]["f1"] == max(h["f1"] for h in more) and more[-1]["f1"] > 0.5, more

    again = ["--teacher", runs / "ball-tracknet-d6.pt", "--cache", TMP / "cache2", "--out", TMP / "runs2", "--width", 4, "--epochs", 1]
    taught = train.train(train.arguments([*args, *map(str, again)]))  # a teacher that knows: now its heatmaps count
    assert taught[0]["loss_teacher"] > 0 and json.loads((TMP / "runs2" / "ball-tracknet-d4.json").read_text())["teacher_validation"]["f1"] > 0.5

    detector = TrackNetV3Detector(TrackNetParams(weights="ball-tracknet-d6.pt", colour=False))
    weights = detector.weights(runs)
    dets, frames, _, size = detector.detect(rv / "videos" / "match2_000.mp4", weights)
    assert frames == FRAMES and size == (W, H) and len(dets) > FRAMES / 4, dets
    assert detector.record()["ball_sha256"] == record["sha256"] and detector.record()["ball_model"] == "ball-tracknet-d6.pt"
    r = evaluate.main(["--rv", str(rv), "--models", str(runs), "--weights", "ball-tracknet-d6.pt"])
    assert r["frames"] == FRAMES / 2 and r["f1"] > 0.5, r


def test_missing_weights_say_so():
    try:
        TrackNetV3Detector(TrackNetParams(weights="ball-tracknet-d32.pt")).weights(TMP)
    except FileNotFoundError as e:
        assert "[ball] weights" in str(e) and "ball-tracknet-d32.pt" in str(e) and "make train-ball" in str(e), e
    else:
        raise AssertionError("no error for a missing file")


if __name__ == "__main__":
    test_score()
    test_augment_keeps_the_ball()
    test_loss_is_lowest_at_the_target()
    test_missing_weights_say_so()
    test_slim_starts_from_the_teacher()
    test_train_then_detect()
    print("ok")
