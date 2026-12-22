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


def test_player_relative_strokes_without_camera_metadata():
    from ricardovsky.engines.strokes.fusion import FusionStrokeSpotter

    for spot in (detect, FusionStrokeSpotter().detect):
        front = forehand_swing()
        front[..., 0] = 1280 - front[..., 0]
        assert spot(pose(front))[0]["type"] == "forehand"
        # Left hand playing towards the viewer, no change of camera.
        left = forehand_swing()
        left = left[:, [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
        assert spot(pose(left), "left")[0]["type"] == "forehand"
        one = forehand_swing()
        one[:, 10, 0] = move(720, 320)
        one[:, 9] = np.nan
        assert spot(pose(one))[0]["type"] == "backhand"


def test_dominance_from_grips_only_when_unspecified():
    from ricardovsky.engines.strokes.relative import dominant_hand

    left = {"grips": {"left": [150, 55]}}
    dual = {"grips": {"left": [150, 55], "right": [165, 50]}}
    objects = {"racket": [None, left, left, dual, left]}
    assert dominant_hand(None, objects) == "left"
    assert dominant_hand("right", objects) == "right"
    assert dominant_hand(None, {"racket": [left, dual, {**left, "tracked": True}]}) == "right"


def test_profile_view_and_supporting_grip():
    p = forehand_swing()
    p[:, [5, 6, 11, 12], 0] = 640
    assert detect(dict(pose(p), viewpoint="side"))[0]["type"] == "unknown"
    p[:, 1], p[:, 2] = [650, 250], [630, 250]
    assert detect(pose(p))[0]["type"] == "backhand"
    p[:, 1], p[:, 2] = [630, 250], [650, 250]
    assert detect(pose(p))[0]["type"] == "forehand"
    row = {"kp": [[650, 400, .1]] * 5, "grips": {"right": [755, 400], "left": [730, 400]}}
    assert detect(pose(p), objects={"racket": [row] * N})[0]["type"] == "backhand"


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
    assert detect(pose(p)) == []  # subtracting hip motion also cancels an unmarked pan
    p[50:, 10, 0] += 300  # the new player also holds the wrist in a different position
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
    assert "3 labelled contacts, 1 live labels, 2 predicted" in r
    assert "| unknown | 1 |" in r  # overhead counts as Unknown
    assert "| a.mp4 | ±0.15 s | 1.00 | 0.67 | 0.80 | 75 ms | 2 |" in r, r
    assert "| backhand | 0 | 1 | 0 | 0 | 0 | 0 |" in r  # the confusion matrix row
    # a live label (no contact, TLD-0030) matches a prediction whose contact is inside it; none here
    assert "| a.mp4 | 0.00 | 0.00 | 0.00 | 0/0 | 1 |" in r, r
    r = evaluate([{"name": "b.mp4", "fps": 25, "pred": pred,
                   "labels": [{"type": "serve", "start_s": 0.5, "contact_s": None, "end_s": 1.5}]}])
    assert "| b.mp4 | 0.50 | 1.00 | 0.67 | 1/1 | 1 |" in r, r
    # a live-only video stays out of the contact table: its predictions are no false contacts of another video
    r = evaluate([{"name": "a.mp4", "fps": 25, "labels": labels[:2], "pred": pred},
                  {"name": "b.mp4", "fps": 25, "pred": pred, "labels": [{"type": "serve", "start_s": 0.5, "contact_s": None, "end_s": 1.5}]}])
    assert "| **all** | ±0.15 s | 1.00 | 1.00 | 1.00 |" in r and "| b.mp4 | ±0.15 s" not in r, r


def forehand_swing():
    """A topspin forehand by v1's rules (the wrists far apart, the racket wrist rising), fastest at frame 50."""
    p = body()
    p[:, 10, 0] = move(560, 960)
    p[:, 10, 1] = move(470, 330)
    return p


def ball_turning(t0, meet, seen=lambda f: f not in (50, 51)):
    """The objects file's ball: in towards the camera, struck at frame t0 (fractional) at meet, then away; gravity on
    both flights; unseen (blurred) at frames 50 and 51."""
    def at(f):
        d = f - t0
        v = (12.0, 30.0) if d < 0 else (-6.0, -24.0)  # px per frame: 7.5 and 4.8 torso lengths/s at 25 fps
        return [meet[0] + v[0] * d, meet[1] + v[1] * d + 0.15 * d * d, 0.9]
    return {"ball": [at(f) if 38 <= f <= 62 and seen(f) else None for f in range(N)], "racket": None}


def test_fusion_contact_and_side():
    """TLD-0016: contact where the ball's flights meet, between frames; the ball's side of the body decides forehand
    or backhand over the wrists."""
    from ricardovsky.engines.strokes.fusion import FusionStrokeSpotter

    fusion, p = FusionStrokeSpotter().detect, forehand_swing()
    (s,) = fusion(pose(p), objects=ball_turning(50.4, (900, 400)))
    assert s["contact_from"] == "ball" and abs(s["contact_s"] - 50.4 / FPS) <= 0.01 and s["type"] == "forehand", s
    (s,) = fusion(pose(p), objects=ball_turning(50.4, (560, 400)))  # on the left of the hips (x 640), wrists apart
    assert s["type"] == "backhand", s
    (s,) = fusion(pose(p), objects=ball_turning(50.4, (1250, 100)))  # far from the racket: not this stroke's ball
    assert s["contact_from"] == "wrist" and s["contact_s"] == 50 / FPS, s
    assert fusion(pose(p)) == fusion(pose(p), objects={"ball": [None] * N}) == RuleStrokeSpotter().detect(pose(p))


def test_fusion_slice_from_the_racket_head():
    """The racket head falls through contact while the wrist rises: a slice by the head, a topspin by the wrist."""
    from ricardovsky.engines.strokes.fusion import FusionStrokeSpotter

    head_y = move(330, 470)
    racket = [{"box": [0, 0, 1, 1], "kp": [[800, y - 40, 0.9], [800, y + 40, 0.9], [760, y + 150, 0.9], [770, y, 0.9],
                                           [830, y, 0.9]]} for y in head_y]
    (s,) = FusionStrokeSpotter().detect(pose(forehand_swing()), objects={"ball": [None] * N, "racket": racket})
    assert s["type"] == "forehand_slice", s


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
