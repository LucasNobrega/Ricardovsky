"""Stroke spotting self-check (TLD-0010) on synthetic keypoint tracks, no video or GPU: python -m tests.test_strokes"""
import numpy as np

from ricardovsky.engines.strokes.evaluate import evaluate, match
from ricardovsky.engines.strokes.rules import RuleStrokeSpotter

detect = RuleStrokeSpotter().detect

FPS, N = 25, 100
SH, HIP, ANK = 300, 430, 650  # y of shoulders, hips, ankles: torso 130 px, the player near the baseline


def body():
    """(N, 17, 2) a player standing still, seen from behind; wrists by the hips."""
    p = np.full((N, 17, 2), np.nan)
    for i, (x, y) in {5: (600, SH), 6: (680, SH), 9: (590, HIP), 10: (690, HIP), 11: (610, HIP), 12: (670, HIP),
                      15: (610, ANK), 16: (670, ANK)}.items():
        p[:, i] = x, y
    return p


def swing(p, wrist, c, dx, dy):
    """The wrist sweeps (dx, dy) px in 10 frames centred on c, then stays."""
    t = np.clip((np.arange(N) - (c - 5)) / 10, 0, 1)
    p[:, wrist, 0] += t * dx
    p[:, wrist, 1] += t * dy
    return p


def move(a, b, c=50):
    """a -> b along a smooth step whose speed peaks at frame c (the contact)."""
    return a + (b - a) / (1 + np.exp(-(np.arange(N) - c) / 1.2))


def pose(p, cuts=()):
    pts = [[None if np.isnan(k).any() else k.tolist() for k in f] for f in p]
    return {"fps": FPS, "width": 1280, "height": 720, "smooth": pts, "id_switches": list(cuts)}



def test_contact_and_forehand():
    p = body()
    p[:, 10, 0] = move(560, 960)  # back to front, fast at 50
    p[:, 10, 1] = move(470, 330)  # low to high: topspin
    (s,) = detect(pose(p))
    assert s["type"] == "forehand" and abs(s["contact_s"] - 50 / FPS) <= 1 / FPS, s

    p[:, 10, 1] = move(330, 470)  # high to low: a slice
    assert detect(pose(p))[0]["type"] == "forehand_slice"

    # a left-hander's forehand is a mirrored right-hander's: the same stroke, with hand="left"
    m = p.copy()
    m[..., 0] = 1280 - m[..., 0]
    m = m[:, [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
    assert detect(pose(m), "left")[0]["type"] == "forehand_slice"


def test_two_handed_backhand():
    p = body()
    for w, x0 in [(9, 760), (10, 790)]:  # both wrists together, from the racket side across to the other
        p[:, w, 0] = move(x0, x0 - 360)
        p[:, w, 1] = move(470, 330)
    (s,) = detect(pose(p))
    assert s["type"] == "backhand", s


def test_serve():
    p = body()
    p[:, 9, 1] = np.interp(np.arange(N), [0, 15, 25, 40, N], [HIP, HIP, 150, 150, HIP])  # the toss: lowest at 15
    p[:, 10, 1] = move(HIP, 160)  # racket up fast, contact at 50
    (s,) = detect(pose(p))
    assert s["type"] == "serve" and abs(s["contact_s"] - 50 / FPS) <= 1 / FPS, s
    assert abs(s["start_s"] - 15 / FPS) <= 1 / FPS, s  # the toss starts


def test_no_peak_across_a_cut():
    p = body()
    p[50:, :, 0] += 300  # a camera cut: every point jumps at frame 50, nobody swung
    assert detect(pose(p, cuts=[50])) == []
    assert detect(pose(p)), "without the cut the jump looks like a stroke: the test proves nothing"


def test_split_step_start():
    p = body()
    p[:, 10, 0] = move(560, 960)
    p[:, 10, 1] = move(470, 330)
    hop = np.interp(np.arange(N), [0, 22, 26, 30, 34, N], [0, 0, -20, 15, 0, 0])  # up, land low at 30, back
    p[:, [5, 6, 11, 12], 1] += hop[:, None]
    (s,) = detect(pose(p))
    assert abs(s["start_s"] - 30 / FPS) <= 1 / FPS, s


def test_evaluate():
    pred = [{"type": "serve", "start_s": 0, "contact_s": 1.0, "end_s": 2}, {"type": "forehand", "start_s": 3, "contact_s": 4.05, "end_s": 5}]
    labels = [{"type": "serve", "start_s": 0, "contact_s": 1.1, "end_s": 2}, {"type": "backhand", "start_s": 3, "contact_s": 4.0, "end_s": 5},
              {"type": "overhead", "start_s": 6, "contact_s": 7.0, "end_s": 8}, {"type": "serve", "start_s": 9, "contact_s": None, "end_s": 10}]
    assert match(pred, labels[:3], 0.15) == [(1, 1), (0, 0)] and match(pred, labels[:3], 0.04) == []
    r = evaluate([{"name": "a.mp4", "fps": 25, "labels": labels, "pred": pred}])
    assert "3 labelled contacts (1 labels without a contact skipped), 2 predicted" in r
    assert "| unknown | 1 |" in r  # overhead counts as Unknown
    assert "| a.mp4 | ±0.15 s | 1.00 | 0.67 | 0.80 | 75 ms | 2 |" in r, r
    assert "| backhand | 0 | 1 | 0 | 0 | 0 | 0 |" in r  # the confusion matrix row


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
