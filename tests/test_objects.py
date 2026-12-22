"""Ball and racket self-check (TLD-0011) on synthetic tracks, no GPU, no weights: python -m tests.test_objects"""
import numpy as np

from ricardovsky.domain.court import METRES
from ricardovsky.domain.geometry import Court
from ricardovsky.engines.ball.track import (
    BallTrack,
    CourtEventClassifier,
    NearestPicker,
    QuadraticFlightTracker,
    TrackParams,
)
from ricardovsky.engines.racket.train import RacketTrainer
from ricardovsky.engines.racket.yolo import WristSelector

in_reach, label = CourtEventClassifier.in_reach, RacketTrainer.label


def clean(dets, n_frames, fps, width, cuts=(), pose=None, ground=None):
    return BallTrack(QuadraticFlightTracker(), CourtEventClassifier()).clean(dets, n_frames, fps, width, cuts, pose, ground)


def pick(cands, fps, width, params):
    return NearestPicker(params).pick(cands, fps, width)


def to_court(point, keypoints, metres):
    assert metres == METRES
    return Court(keypoints).to_metres(point)


def near(rackets, joints, hand=None):
    return WristSelector().near(rackets, joints, hand)

FPS, W = 50, 1280


def throw(f0, f1, p0, v, g=900.0):
    """Image positions of a ball thrown from p0 with velocity v (px/s), screen gravity g (px/s², down)."""
    t = (np.arange(f0, f1) - f0) / FPS
    return {f: (p0[0] + v[0] * s, p0[1] + v[1] * s + 0.5 * g * s * s) for f, s in zip(range(f0, f1), t)}


def test_flight_outlier_gap_bounce():
    # down the screen for 20 frames, bounce at frame 20, back up the screen for 20
    down = throw(0, 21, (200, 300), (600, 200))
    x20, y20 = down[20]
    up = throw(20, 40, (x20, y20), (600, -400))
    dets = {**down, **up}
    dets[10] = (dets[10][0] + 80, dets[10][1] - 60)  # a false detection mid-flight
    for f in (25, 26, 27):  # occluded
        del dets[f]
    dets[60] = (900, 100)  # a lone blob later on: no ball
    track, filled, events, dropped = clean(dets, 70, FPS, W)
    assert dropped == [10, 60], dropped
    assert filled == [10, 25, 26, 27], filled
    truth = {**down, **up}
    for f in (10, 25, 26, 27):
        assert np.hypot(*np.subtract(track[f], truth[f])) < 2, (f, track[f], truth[f])
    assert events == [(20, "bounce", None)], events
    assert track[60] is None and track[45] is None


def test_pick_skips_a_fixed_spot():
    ball = throw(0, 40, (200, 300), (600, 200))
    spot = (1000.0, 200.0, 0.9)  # a bright fixed spot (a logo, a line crossing), the biggest blob on odd frames
    cands = {f: [spot, (*xy, 0.8)] if f % 2 else [(*xy, 0.8), spot] for f, xy in ball.items()}
    picked = pick(cands, FPS, W, TrackParams())
    assert all(np.allclose(picked[f][:2], ball[f]) for f in ball), "followed the spot"


def test_pick_skips_a_ball_lying_on_the_court_while_the_camera_pans():
    """A pan slides a ball lying on the court across the picture (400 px/s), but on the court it stays put. It is seen
    only now and then (the detector's background holds it)."""
    ball = throw(0, 40, (200, 300), (600, 200))  # shorter than static_s: the window is clipped to the video
    lying = {f: (1000.0 - 8 * f, 200.0, 0.9) for f in ball}  # the biggest blob

    def ground(frames, points):  # a toy court: 50 px a metre, the picture's origin panning 8 px a frame
        return (np.asarray(points, float) + np.c_[8 * np.asarray(frames), np.zeros(len(frames))]) / 50
    cands = {f: [lying[f], (*xy, 0.8)] if f % 3 < 2 else [(*xy, 0.8)] for f, xy in ball.items()}  # seen 2 frames in 3
    assert not all(np.allclose(pick(cands, FPS, W, TrackParams())[f][:2], ball[f]) for f in ball)  # in the picture
    picked = NearestPicker(TrackParams()).pick(cands, FPS, W, ground)
    assert all(np.allclose(picked[f][:2], ball[f]) for f in ball), "followed the ball lying on the court"


def test_play_is_the_rallies():
    """#52: the ball seen 2-6 s and 7-9 s (one rally: a 1 s gap), a stray 0.2 s flight at 15 s, nothing else in 20 s."""
    fps, track = 10, [None] * 200
    for f in [*range(20, 60), *range(70, 90), *range(150, 152)]:
        track[f] = (1.0, 1.0)
    play = BallTrack(QuadraticFlightTracker(), CourtEventClassifier()).play(track, fps)
    assert play == [[0.5, 10.0]], play  # 1.5 s before the first ball, 1 s after the last; the stray flight is dead time
    assert BallTrack(QuadraticFlightTracker(), CourtEventClassifier()).play([None] * 50, fps) == []


def held_swing(n=60, c=30, miss=(29, 30, 31), L=120.0):
    """A racket held in the right hand: the forearm turning slowly, the racket swinging 150 degrees to it in ~6 frames
    around frame c. (near detections, the pose's smooth keypoints, the true keypoints (n, 5, 2)); missed frames: None."""
    t = np.arange(n)
    phi = np.radians(-30 + 20 * np.sin(t / 15))
    th = phi + np.radians(-60 + 150 / (1 + np.exp(-(t - c) / 2.0)))
    elbow = np.c_[500 + 3 * t, 400 + 0 * t]
    wrist = elbow + 60 * np.c_[np.cos(phi), np.sin(phi)]
    u, across = np.c_[np.cos(th), np.sin(th)], np.c_[-np.sin(th), np.cos(th)]
    handle = wrist + 10 * u
    pts = np.stack([handle + L * u, handle + 0.55 * L * u, handle, handle + 0.75 * L * u + 0.25 * L * across,
                    handle + 0.75 * L * u - 0.25 * L * across], 1)
    smooth = [[None] * 17 for _ in t]
    for f in t:
        smooth[f][8], smooth[f][10] = elbow[f].tolist(), wrist[f].tolist()
    return [None if f in miss else ([0, 0, 1, 1], [[*q, 0.9] for q in pts[f]]) for f in t], smooth, pts


def test_racket_held_through_a_missed_swing():
    """TLD-0028: the 3 fastest frames of a 150-degree swing missed; the held racket fills them along the arc (a
    straight line between the detections cuts the corner); a wrong detection is replaced; long gaps are estimated separately."""
    from ricardovsky.engines.racket.track import HeldRacketTracker

    near, smooth, truth = held_swing()
    out = HeldRacketTracker().track(near, smooth, "right", 25)
    for f in (29, 30, 31):
        assert out[f]["tracked"] and np.linalg.norm(np.array(out[f]["kp"])[0, :2] - truth[f, 0]) < 0.05 * 120, f
        line = truth[28, 0] + (truth[32, 0] - truth[28, 0]) * (f - 28) / 4
        assert np.linalg.norm(line - truth[f, 0]) > 0.1 * 120  # interpolating the points: 0.13-0.18 lengths off
    assert not out[28]["tracked"]
    assert all(out[28]["kp"][i] == near[28][1][i] for i in (0, 1, 3, 4))

    wrong = list(near)
    hx, hy = near[20][1][2][:2]
    wrong[20] = (near[20][0], [[hx - (q[1] - hy), hy + (q[0] - hx), q[2]] for q in near[20][1]])  # turned 90 degrees
    out = HeldRacketTracker().track(wrong, smooth, "right", 25)
    assert out[20]["tracked"] and np.linalg.norm(np.array(out[20]["kp"])[0, :2] - truth[20, 0]) < 0.1 * 120

    swapped = [(r[0], [[2 * smooth[f][10][0] - q[0], q[1], q[2]] for q in r[1]]) if r and f >= 45 else r
               for f, r in enumerate(near)]  # from frame 45 the racket points the other way for good: kept as seen
    out = HeldRacketTracker().track(swapped, smooth, "right", 25)
    for f, o in enumerate(out[45:], 45):
        assert not o["tracked"] and all(o["kp"][i] == swapped[f][1][i] for i in (0, 1, 3, 4))
        assert o["kp"][2][:2] == smooth[f][10]

    near, smooth, _ = held_swing(miss=range(20, 40))  # 0.8 s without the racket: longer than max_gap_s
    from ricardovsky.domain.labelling import guess
    from ricardovsky.engines.racket.track import HeldParams

    out = HeldRacketTracker().track(near, smooth, "right", 25)
    for f in range(20, 40):
        r = out[f]
        assert r["tracked"] and r["inferred"] and r["kp"][2][:2] == smooth[f][10]
        assert all(q[2] < 0.3 for q in r["kp"]) and guess(r, 1280, 720) == []
    assert HeldRacketTracker(HeldParams(carry_s=0)).track(near, smooth, "right", 25)[20:40] == [None] * 20


def test_racket_projection_requires_same_shot_and_arm_motion():
    from ricardovsky.engines.racket.track import HeldParams, HeldRacketTracker

    near, smooth, _ = held_swing(miss=range(15, 45))
    tracker = HeldRacketTracker()
    # Recover a wrist briefly hidden behind the torso, but not a lost player.
    for f in range(25, 32):
        smooth[f][10] = None
    out = tracker.track(near, smooth, "right", 25)
    assert all(r["inferred"] for r in out[15:45])
    assert np.linalg.norm(np.subtract(out[28]["kp"][2][:2], out[27]["kp"][2][:2])) < 10
    missing = smooth.copy()
    missing[26:32] = [None] * 6
    assert tracker.track(near, missing, "right", 25)[26:32] == [None] * 6
    assert tracker.track(near, [smooth[0]] * 60, "right", 25)[15:45] == [None] * 30
    assert HeldRacketTracker(HeldParams(carry_s=1)).track(near, smooth, "right", 25)[15:45] == [None] * 30
    # No detection in the new view. A wrist by itself is insufficient.
    out = tracker.track(near[:45], smooth[:45], "right", 25, cuts=[20])
    assert out[20:] == [None] * 25
    assert tracker.track([None] * 60, smooth, "left", 25) == [None] * 60


def test_background_input():
    """The ball net's input, against the definition in numpy: the median of the shot's samples, then the last 4 frames."""
    from ricardovsky.engines.ball.tracknet import Background

    rng = np.random.default_rng(4)
    frames = rng.integers(0, 256, (40, 6, 8, 3), np.uint8)
    bg, cut, samples, median = Background(9.0), 25, [], None  # a sample every 3rd frame, a median about once a second
    for i, frame in enumerate(frames):
        got = bg.input(i, frame, i == cut).numpy()
        first = cut if i >= cut else 0
        if i == cut:
            samples = []
        if i % 3 == 0 or not samples:
            samples.append(frame / 255)
            if len(samples) < 4 or i % 9 == 0:
                median = np.median(samples, axis=0)
        want = [median, *(frames[max(j, first)] / 255 for j in range(i - 3, i + 1))]
        assert np.allclose(got, np.concatenate(want, 2).transpose(2, 0, 1), atol=1e-6), i


def test_grip_follows_dominant_wrist():
    from ricardovsky.domain.labelling import guess
    from ricardovsky.engines.racket.track import (
        HeldRacketTracker,
        InterpRacketTracker,
        NoRacketTracker,
    )

    near, smooth, _ = held_swing()
    for joints in smooth:
        joints[7], joints[9] = joints[8], [joints[10][0] + 30, joints[10][1]]
    original = near[0][1][2].copy()
    for tracker in (HeldRacketTracker(), InterpRacketTracker(), NoRacketTracker()):
        for hand, wrist in (("left", 9), ("right", 10), (None, 10)):
            out = tracker.track(near, smooth, hand, 25)
            assert out[0] and (out[30] is None) == (tracker.name == "none")
            raw = {"box": near[0][0], "kp": near[0][1]}
            assert guess(out[0], 1280, 720) == guess(raw, 1280, 720)
            for r, joints in zip(out, smooth):
                if r:
                    assert r["wrist"] == wrist and r["kp"][2][:2] == joints[wrist]
                    cx, cy, w, h = r["box"]
                    x, y = joints[wrist]
                    assert abs(x - cx) <= w / 2 + 1e-6 and abs(y - cy) <= h / 2 + 1e-6
        # Never switch to the other hand if the selected wrist is missing.
        missing = [smooth[0].copy()]
        missing[0][9] = None
        solo = tracker.track(near[:1], missing, "left", 25)[0]
        assert solo["kp"][2] == original and near[0][1][2] == original


def test_objects_step_tracks_the_racket():
    """The Ball and racket step's racket pass: every detection per frame, the selector's choice, then the tracker."""
    from types import SimpleNamespace

    from ricardovsky.engines.racket.track import HeldRacketTracker
    from ricardovsky.worker.steps import ObjectsStep

    near, smooth, _ = held_swing()
    detector = SimpleNamespace(detect=lambda video, weights, progress=None, total=None, **kwargs: [[r] if r else [] for r in near])
    step = SimpleNamespace(racket={"detector": detector, "selector": WristSelector(), "tracker": HeldRacketTracker()})
    out = ObjectsStep.rackets(step, "v.mp4", "w.pt", smooth, "right", {"frames": 60, "fps": 25}, [], lambda x: None)
    assert len(out) == 60 and [o["tracked"] for o in out[28:33]] == [False, True, True, True, False]


def test_racket_trackers_scored_alike():
    """interp fills on the straight line between detections; eval-racket's score runs any tracker on a labelled clip."""
    from ricardovsky.engines.racket import evaluate
    from ricardovsky.engines.racket.track import (
        HeldRacketTracker,
        InterpRacketTracker,
        NoRacketTracker,
    )

    near, smooth, truth = held_swing()
    out = InterpRacketTracker().track(near, smooth, "right", 25)
    line = np.array(near[28][1])[0, :2] + (np.array(near[32][1])[0, :2] - np.array(near[28][1])[0, :2]) / 2
    assert out[30]["tracked"] and np.allclose(out[30]["kp"][0][:2], line, atol=0.1)
    gt = {f: [{"bbox": [0, 0, 120, 120], "kp": [v for q in truth[f] for v in (*q, 2)]}] for f in (20, 30)}
    clip = {"fps": 25, "smooth": smooth, "id_switches": [], "dets": [[r] if r else [] for r in near], "gt": gt}
    for tracker in (HeldRacketTracker(), InterpRacketTracker(), NoRacketTracker()):
        report = evaluate.score([clip], WristSelector(), tracker)
        assert report.startswith("2 labelled frames") and "| filled |" in report


def test_never_across_a_cut():
    dets = throw(0, 30, (200, 300), (600, 0), g=0)
    del dets[15]
    track, filled, _, _ = clean(dets, 30, FPS, W, cuts=[15])
    assert 15 not in filled and track[15] is None  # the gap sits on a cut: no fill
    track, filled, _, _ = clean(dets, 30, FPS, W)
    assert filled == [15]


def test_too_fast_is_two_objects():
    a = throw(0, 10, (100, 300), (300, 0), g=0)
    b = throw(10, 20, (1100, 300), (300, 0), g=0)  # 1000 px in one frame: not the same ball
    track, _, events, dropped = clean({**a, **b}, 20, FPS, W)
    assert not dropped and not events and all(track[f] is not None for f in range(20))


def test_near_player_hit_is_not_a_bounce():
    down = throw(0, 21, (200, 300), (600, 200))
    up = throw(20, 40, down[20], (600, -400))
    joints = [None] * 17
    joints[8], joints[10] = (down[20][0], down[20][1] - 90), (down[20][0] + 10, down[20][1] - 40)  # elbow, wrist
    pose = [joints] * 40
    _, _, events, _ = clean({**down, **up}, 40, FPS, W, pose=pose)
    assert events == [(20, "hit", None)], events
    assert not in_reach(joints, (down[20][0] + 300, down[20][1]), 3.5)


def test_court_decides_bounce_or_hit():
    # the same turn: a bounce where its ground point is on the court, a hit (the ball is in the air) where it is not
    down = throw(0, 21, (200, 300), (600, 200))
    up = throw(20, 40, down[20], (600, -400))
    for metres, kind in [((2.0, 8.0), "bounce"), ((1.0, 18.0), "hit")]:
        _, _, events, _ = clean({**down, **up}, 40, FPS, W, ground=lambda f, xy, m=metres: m)
        assert events == [(20, kind, metres if kind == "bounce" else None)], events


def test_bounce_to_court_metres():
    h = np.array([[40.0, 0, 640], [0, 20, 360], [0, 0.001, 1]])  # some homography metres -> pixels
    px = lambda m: (h @ [*m, 1])[:2] / (h @ [*m, 1])[2]
    kps = [px(m) for m in METRES]
    assert np.allclose(to_court(px((1.5, -7.0)), kps, METRES), (1.5, -7.0), atol=0.01)


def test_near_racket():
    joints = [None] * 17
    joints[8], joints[10] = (500, 300), (500, 350)  # right elbow, wrist: a 50 px forearm
    joints[7], joints[9] = (300, 300), (300, 350)  # left
    kp = lambda hx, hy: [[hx, hy - 80, 0.9], [hx, hy - 30, 0.9], [hx, hy, 0.9], [hx - 15, hy - 55, 0.9], [hx + 15, hy - 55, 0.9]]
    held, other = ([0, 0, 40, 90], kp(510, 360)), ([0, 0, 40, 90], kp(900, 360))  # handle 14 px from the right wrist
    assert near([other, held], joints, "right") == held
    assert near([other], joints, "right") is None  # nearest, but 400 px away: beyond a forearm
    assert near([held], joints, "left") is None  # the left hand holds nothing
    assert near([held], joints, None) == held  # hand unknown: either wrist
    assert near([held], None, "right") is None
    joints[6], joints[12] = (500, 230), (500, 380)
    joints[8] = (500, 349)  # forearm pointing towards the camera
    assert near([held], joints, "right") == held
    assert near([other], joints, "right") is None


def test_racket_label():
    a = {"bbox": [960, 540, 192, 108], "keypoints": [1056, 594, 1, 960, 540, 2, 0, 0, 0, 1000, 600, 1, 1100, 500, 1]}
    v = label(a, 1920, 1080).split()
    assert v[:5] == ["0", "0.550000", "0.550000", "0.100000", "0.100000"], v
    assert v[5:8] == ["0.550000", "0.550000", "1"] and v[11:14] == ["0.000000", "0.000000", "0"], v


if __name__ == "__main__":
    test_near_racket()
    test_racket_label()
    test_near_player_hit_is_not_a_bounce()
    test_court_decides_bounce_or_hit()
    test_bounce_to_court_metres()
    test_flight_outlier_gap_bounce()
    test_pick_skips_a_fixed_spot()
    test_racket_held_through_a_missed_swing()
    test_racket_projection_requires_same_shot_and_arm_motion()
    test_background_input()
    test_grip_follows_dominant_wrist()
    test_objects_step_tracks_the_racket()
    test_racket_trackers_scored_alike()
    test_pick_skips_a_ball_lying_on_the_court_while_the_camera_pans()
    test_play_is_the_rallies()
    test_never_across_a_cut()
    test_too_fast_is_two_objects()
    print("ok")
