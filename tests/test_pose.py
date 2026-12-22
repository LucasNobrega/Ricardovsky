"""Pose engine self-check on synthetic tracks: stitching, smoothing, the JSON contract, the import rule. python -m tests.test_pose"""
import ast
import json
from pathlib import Path

import numpy as np

from ricardovsky.engines.pose.contract import NAMES, contract
from ricardovsky.engines.pose.smooth import SavitzkyGolaySmoother
from ricardovsky.engines.pose.stitch import HeightStitcher, LargestStitcher


def smooth(kps, fps, cuts=()):
    return SavitzkyGolaySmoother().smooth(kps, fps, cuts)


def stitch(boxes, fps, ground=None):
    return HeightStitcher().stitch(boxes, fps, ground)


def test_smooth():
    fps, n = 30, 120
    t = np.arange(n)
    truth = np.stack([100 + 50 * np.sin(t / 8), 200 + 30 * np.cos(t / 8)], axis=1)
    rng = np.random.default_rng(0)
    kps = np.zeros((n, 17, 3))
    kps[:, :, :2] = truth[:, None] + rng.normal(0, 3, (n, 17, 2))
    kps[:, :, 2] = 0.9
    kps[40:44, 0, 2] = 0.1  # short occlusion (4 frames) -> filled
    kps[80:100, 0, 2] = 0.1  # long absence (20 frames) -> stays empty
    kps[:, 1, 2] = 0.1  # never seen -> empty

    out = smooth(kps, fps)
    assert not np.isnan(out[40:44, 0]).any()
    assert np.isnan(out[80:100, 0]).all()
    assert np.isnan(out[:, 1]).all()
    raw_err = np.abs(kps[:80, 2, :2] - truth[:80]).mean()
    sm_err = np.abs(out[:80, 2] - truth[:80]).mean()
    assert sm_err < raw_err * 0.7, (raw_err, sm_err)


def test_smooth_keeps_wrist_peak():
    # the wrist at contact: a 300 px swing peaking at frame 60, about 0.25 s wide at 23.976 fps
    fps, t = 23.976, np.arange(120)
    kps = np.zeros((120, 17, 3))
    kps[:, :, 0] = 500 + 300 * np.exp(-(((t - 60) / 3) ** 2))[:, None]
    kps[:, :, 1], kps[:, :, 2] = 400, 0.9
    out = smooth(kps, fps)
    assert abs(out[60, 9, 0] - kps[60, 9, 0]) <= 5, out[58:63, 9, 0]
    assert np.abs(out[:, 9] - kps[:, 9, :2]).max() <= 5


def box_track(frames, cx, cy, w=100, h=200):
    return {f: (cx, cy, w, h) for f in frames}


def test_smooth_never_crosses_a_cut():
    fps = 25
    raw = np.full((60, 17, 3), np.nan)
    raw[:30] = [1150, 400, 0.9]  # the player before the cut ...
    raw[31:] = [650, 400, 0.9]  # ... and 500 px away after it; frame 30 is the 1-frame hole at the cut
    sm = smooth(raw, fps, cuts=[31])
    assert np.isnan(sm[30]).all()  # the hole stays a hole, not a point in the middle of the court
    assert np.abs(sm[:30, :, 0] - 1150).max() < 1 and np.abs(sm[31:, :, 0] - 650).max() < 1  # no blending at the edges


def test_stitch_ignores_a_blip_in_a_hole():
    fps = 25
    boxes = {1: box_track([*range(40), *range(46, 100)], 500, 600),
             2: box_track([41, 42], 1100, 600)}  # full-size false positive, 2 frames, inside the player's own hole
    chosen, switches = stitch(boxes, fps)
    assert set(chosen.values()) == {1} and switches == []


def test_stitch_bridges_id_switch():
    fps = 25  # max wait 0.5 s = 12.5 frames
    boxes = {
        1: box_track(range(50), 500, 600),  # near player, lost at frame 49
        2: box_track(range(55, 100), 540, 600),  # same player, new id 5 frames later, 40 px away
        3: box_track(range(52, 100), 1500, 300, 40, 80),  # ball kid starting first, but far away
        4: box_track(range(100), 900, 200, 30, 60),  # far player, there all along
    }
    chosen, switches = stitch(boxes, fps)
    assert chosen == {**dict.fromkeys(range(50), 1), **dict.fromkeys(range(55, 100), 2)}
    assert switches == [55]

    # an id that starts before the seed is stitched backwards with the same rule
    boxes[5] = box_track(range(-20, -3), 520, 600)
    chosen, switches = stitch(boxes, fps)
    assert chosen[-20] == 5 and switches == [0, 55]


def test_stitch_keeps_both_sides_of_a_crossfade():
    fps = 25  # the US Open clip: the old and the new id overlap by 8-9 frames at every transition
    boxes = {1: box_track(range(233), 1200, 630, 150, 380),
             13: box_track(range(224, 800), 1110, 690, 150, 460),  # starts 9 frames before 1 ends
             23: box_track(range(790, 3313), 1100, 680, 150, 450),  # the seed; 10 frames over 13's end
             3: box_track(range(800), 300, 500, 60, 150)}  # the far player, always there, too small
    chosen, switches = stitch(boxes, fps)
    assert set(chosen) == set(range(3313)) and set(chosen.values()) == {1, 13, 23}
    assert chosen[228] == 13 and chosen[795] == 23  # overlap frames stay with the id chosen first
    assert switches == [224, 790]
    boxes[99] = box_track(range(700, 900), 1105, 685, 150, 450)  # 100 frames of overlap: another person, not a fade
    chosen, _ = stitch(boxes, fps)
    assert 99 not in chosen.values()


def test_largest_visible_person_overrides_accumulated_area():
    boxes = {1: box_track(range(100), 100, 500, 100, 200),
             2: box_track(range(20, 25), 700, 500, 180, 150)}
    boxes[2][21] = (700, 500, 100, 200)  # tied, retain id 2
    boxes[2][22] = (700, 500, 90, 150)
    chosen, cuts = LargestStitcher().stitch(boxes, 25)
    assert [chosen[i] for i in range(19, 26)] == [1, 2, 2, 1, 2, 2, 1]
    assert cuts == [20, 22, 23, 25]
    raw = np.array([[[chosen[f], 100, .9]] * 17 for f in range(100)])
    assert np.allclose(smooth(raw, 25, cuts)[:, 0, 0], raw[:, 0, 0])
    picked, cuts = LargestStitcher().stitch(boxes, 25, picks=[(20, 100, 500)])
    assert set(picked.values()) == {1} and cuts == []


def test_largest_person_respects_court_halves():
    boxes = {1: box_track(range(10), 100, 500, 80, 200),
             2: box_track(range(10), 700, 200, 140, 250)}

    def ground(frames, points):
        return np.array([[0, 400 - y] for _, y in points])

    tracker = LargestStitcher()
    assert tracker.stitch(boxes, 25, ground)[0] == dict.fromkeys(range(10), 1)
    assert tracker.stitch(boxes, 25, ground, "far")[0] == dict.fromkeys(range(10), 2)
    assert tracker.stitch(boxes, 25, None, "far") == ({}, [])
    assert tracker.stitch({}, 25) == ({}, [])


def test_long_crossfades_keep_the_player_and_reject_spectators():
    # Three overlapping camera angles, with a spectator close to the departing player.
    boxes = {1: box_track(range(100), 400, 500, 300, 800),
             2: box_track(range(82, 180), 1000, 500, 300, 800),
             3: box_track(range(162, 260), 500, 500, 300, 800),
             4: box_track(range(96, 150), 420, 400, 100, 170)}
    for picks in ([], [(10, 400, 500), (200, 500, 500)]):
        chosen, _ = HeightStitcher().stitch(boxes, 24, picks=picks)
        assert set(chosen) == set(range(260))
        assert [chosen[f] for f in (10, 130, 200)] == [1, 2, 3]
        assert 4 not in chosen.values()
    # No matching new view: never continue onto a tiny bystander.
    chosen, _ = stitch({k: boxes[k] for k in (1, 4)}, 24)
    assert set(chosen.values()) == {1}


def test_every_pick_precedes_automatic_continuations():
    boxes = {1: box_track(range(50), 300, 500),
             2: box_track(range(50, 110), 310, 500),  # plausible continuation, wrong person
             3: box_track(range(52, 110), 1000, 500)}
    for picks in ([(10, 300, 500), (65, 1000, 500)], [(65, 1000, 500), (10, 300, 500)]):
        chosen, _ = HeightStitcher().stitch(boxes, 25, picks=picks)
        assert set(chosen.values()) == {1, 3} and chosen[65] == 3


def test_stitch_rejects_far_or_late_id():
    fps = 25
    boxes = {1: box_track(range(50), 500, 600),
             2: box_track(range(55, 100), 650, 600, 40, 80),  # 150 px > one box-width: another person
             3: box_track(range(70, 100), 500, 600, 40, 80)}  # right place, but 20 frames (0.8 s) later
    chosen, switches = stitch(boxes, fps)
    assert set(chosen.values()) == {1} and switches == []


def test_stitch_reseeds_after_a_cut():
    fps = 25
    boxes = {1: box_track(range(50), 500, 600),
             2: box_track(range(52, 100), 1200, 500),  # camera cut: the player, same size, somewhere else
             3: box_track(range(52, 100), 900, 200, 40, 80),  # far player in the new shot: too small to seed
             4: box_track(range(40, 60), 300, 600, 90, 190)}  # big but overlaps the chosen frames: never taken
    chosen, switches = stitch(boxes, fps)
    assert chosen == {**dict.fromkeys(range(50), 1), **dict.fromkeys(range(52, 100), 2)}
    assert switches == [52]


def test_stitch_skips_the_far_half():
    """#18: after a cut, a close-up of the far player passes the height gate; with the court it is never taken."""
    fps = 25
    boxes = {1: box_track(range(50), 500, 600),  # the near player, feet at y 700 px
             2: box_track(range(52, 100), 1200, 300, 100, 210)}  # after a cut: the far player in close-up, feet at y 405
    chosen, _ = stitch(boxes, fps)
    assert 2 in chosen.values()  # box size alone takes it

    def ground(frames, points):  # the court: feet below image y 500 are on the near half; frames 95+ have no court
        return np.array([[0.0, np.nan if f >= 95 else (-10.0 if y > 500 else 8.0)] for f, (_, y) in zip(frames, points)])
    chosen, switches = stitch(boxes, fps, ground)
    assert chosen == dict.fromkeys(range(50), 1) and switches == []
    assert stitch({2: boxes[2]}, fps, ground) == ({}, [])  # nobody on the near half: no player


def test_stitch_the_far_player():
    """TLD-0022: half="far" stitches among the ids on the far half only, and needs the court."""
    fps = 25
    boxes = {1: box_track(range(100), 500, 600),  # the near player, feet at y 700 px
             2: box_track(range(60), 700, 250, 40, 80),  # the far player, feet at y 290
             3: box_track(range(62, 100), 690, 255, 40, 80)}  # the far player again, after an id switch

    def ground(frames, points):
        return np.array([[0.0, -10.0 if y > 500 else 8.0] for _, y in points])
    chosen, switches = HeightStitcher().stitch(boxes, fps, ground, "far")
    assert set(chosen.values()) == {2, 3} and switches == [62]
    assert set(stitch(boxes, fps, ground)[0].values()) == {1}  # the near player as before
    assert HeightStitcher().stitch(boxes, fps, None, "far") == ({}, [])  # no court: no far player


def test_stitch_follows_the_picks():
    """#49: a coach bigger than the player on the near half is seeded by size; a click on the player seeds them
    instead, and nobody else is seeded: the coach is never taken."""
    fps = 25
    boxes = {1: box_track(range(100), 300, 600, 150, 300),  # the coach, near the camera, all along
             2: box_track(range(60), 700, 500),  # the player
             3: box_track(range(62, 100), 690, 505)}  # the player again, after an id switch
    assert set(stitch(boxes, fps)[0].values()) == {1}  # by size: the coach
    chosen, switches = HeightStitcher().stitch(boxes, fps, picks=[(30, 710, 520)])
    assert set(chosen.values()) == {2, 3} and switches == [62]
    assert HeightStitcher().stitch(boxes, fps, picks=[(30, 1500, 100)]) == ({}, [])  # a click on nobody: no player
    x, y, w, _ = boxes[2][30]
    beside = HeightStitcher().stitch(boxes, fps, picks=[(30, x + 0.9 * w, y)])[0]
    assert set(beside.values()) == {2, 3}  # just off the box (the racket side) is still the player


def test_contract():
    fps, n = 23.976, 10
    raw = np.full((n, 17, 3), np.nan)
    raw[:5] = [100.123, 200.456, 0.9]
    raw[2, 9, 2] = 0.3  # below conf -> null in raw
    sm = smooth(raw, fps)
    params = {"model": "yolo26m-pose.pt", "ultralytics": "8.4.244", "tracker": "botsort.yaml", "conf": 0.5,
              "max_gap_s": 0.25, "window_s": 0.15, "polyorder": 2, "commit": "abc1234"}
    d = json.loads(json.dumps(contract("data/clip.mp4", fps, 1920, 1080, raw, sm, params, [3])))
    assert list(d) == ["version", "video", "fps", "frames", "width", "height", "keypoints", "skeleton",
                       "params", "id_switches", "raw", "smooth", "far"]
    assert (d["version"], d["video"], d["frames"], d["id_switches"]) == (1, "clip.mp4", n, [3])
    assert d["keypoints"] == NAMES and all(len(e) == 2 for e in d["skeleton"])
    assert list(d["params"]) == list(params)
    assert len(d["raw"]) == len(d["smooth"]) == n
    assert all(len(f) == 17 for f in d["raw"] + d["smooth"])
    assert d["raw"][0][0] == [100.12, 200.46, 0.9] and d["smooth"][0][0] == [100.12, 200.46]
    assert d["raw"][2][9] is None and d["raw"][7][0] is None and d["smooth"][7][0] is None
    assert d["far"] is None  # not tracked
    d = contract("clip.mp4", fps, 1920, 1080, raw, sm, params, [3], far=(raw, sm, [4]))
    assert d["far"]["id_switches"] == [4] and d["far"]["smooth"][0][0] == [100.12, 200.46]


def test_engines_import_no_project_package():
    """engines/ is pure (video path + params in, dict out): besides itself it imports only the registry and domain/,
    never the DB, the data/ layout, the config or the worker (TLD-0009, TLD-0015)."""
    for path in (Path(__file__).parent.parent / "src" / "ricardovsky" / "engines").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            else:
                continue
            for name in names:
                assert not name.startswith("ricardovsky") or name == "ricardovsky.registry" or \
                    name.startswith(("ricardovsky.engines", "ricardovsky.domain")), f"{path} imports {name}"



def test_stride():
    """A 60 fps video is posed on every 2nd frame: the stitcher sees samples, the frames between are filled by the
    smoother, a pick and an id switch land on the right frames; at 30 fps every frame is posed."""
    from ricardovsky.engines.pose.params import PoseParams
    from ricardovsky.engines.pose.pipeline import PosePipeline

    class Fake:
        params = PoseParams(players="near")

        def version(self):
            return "fake"

        def track(self, video, progress=None, stride=1):
            self.stride, n = stride, 60 // stride  # 1 s of video
            kp = {(1 if i < n // 2 else 2, i): np.array([[100 + i * stride, 300, 0.9]] * 17) for i in range(n)}
            boxes = {t: {i: (100 + i * stride, 300, 100, 200) for (u, i) in kp if u == t} for t in (1, 2)}
            return boxes, kp, n

    for fps, k in ((60.0, 2), (30.0, 1)):
        est = Fake()
        pipe = PosePipeline(est, HeightStitcher(est.params), SavitzkyGolaySmoother(est.params))
        pipe.probe = lambda v, fps=fps: (fps, 60, 1280, 720)
        doc, raw, sm, _ = pipe.run("v.mp4", picks={"near": [(31, 100 + 31, 300)]})
        assert est.stride == k and doc["params"]["stride"] == k and doc["frames"] == len(raw) == 60
        assert np.isnan(raw[1::2, 0, 0]).all() == (k == 2) and not np.isnan(raw[::2, 0, 0]).any()
        # the frames between samples are filled, but not across the id switch (29) nor after the last sample (59)
        assert list(np.flatnonzero(np.isnan(sm[:, 0, 0]))) == ([29, 59] if k == 2 else []), sm[:, 0, 0]
        ok = ~np.isnan(sm[:, 0, 0])
        assert np.allclose(sm[ok, 0, 0], 100 + np.flatnonzero(ok), atol=1), sm[:5, 0, 0]
        assert doc["id_switches"] == [30], doc["id_switches"]  # id 2 from sample 15 = frame 30, the pick's id


def test_hand_landmarks_follow_body_wrists_even_when_crossed():
    from ricardovsky.engines.pose.grip import associate

    joints = [None] * 17
    joints[6], joints[12] = [120, 50], [120, 150]
    joints[10], joints[9] = [130, 90], [155, 90]
    hand = np.zeros((21, 2))
    hand[0] = [129, 90]
    hand[[5, 9, 13, 17]] = [[140, 88], [140, 89], [140, 91], [140, 92]]
    assert associate([hand, hand + [25, 0]], joints, 200, 180) == {"right": [140, 90], "left": [165, 90]}
    assert associate([hand + [60, 0]], joints, 200, 180) == {}
    assert associate([hand], [None] * 17, 200, 180) == {}
    assert associate([hand + [13, 0]], joints, 200, 180) == {}  # indistinguishable wrists


def test_camera_motion_ahead():
    """The tracker's camera motion, worked out ahead side by side: the numbers ultralytics gets one frame at a time."""
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    from ultralytics.trackers.utils.gmc import GMC

    from ricardovsky.engines.pose.yolo import CameraAhead

    world = cv2.GaussianBlur(np.random.default_rng(1).integers(0, 255, (400, 600, 3), np.uint8), (0, 0), 3)
    world = cv2.normalize(world, None, 0, 255, cv2.NORM_MINMAX)
    frames = [world[20 + 2 * i:260 + 2 * i, 30 + 5 * i:350 + 5 * i].copy() for i in range(10)]  # a pan
    frames[6] = np.zeros_like(frames[6])  # a black frame: nothing to follow into it or out of it
    one = GMC()
    want = [one.apply(f) for f in frames]
    with ThreadPoolExecutor(3) as pool:
        ahead, got = CameraAhead(GMC(), pool), []
        for i in range(0, 10, 4):
            ahead.start(frames[i:i + 4])
            got += [ahead.apply(f) for f in frames[i:i + 4]]
    assert all(np.array_equal(a, b) for a, b in zip(want, got, strict=True)) and not ahead.jobs
    assert np.allclose(want[3][:, 2], [-5, -2], atol=.5), want[3]


def test_hands_side_by_side():
    """Landmarkers run side by side: each frame's hand lands on its own frame, none is shared, all are closed."""
    import time

    from ricardovsky.engines.pose.grip import THREADS, GripEstimator

    class Model:
        busy, closed = False, 0

        def close(self):
            assert not self.busy
            Model.closed += 1

    class Hands(GripEstimator):
        def model(self):
            return None, Model()

        def jobs(self, video, doc, tick):
            for f in range(0, doc["frames"], 2):
                tick(f)
                yield f, f, [], []

        def frame(self, image, windows, joints, mp, model):
            assert not model.busy
            model.busy = True
            time.sleep(.004 if image % 8 == 0 else .001)  # later frames finish first
            model.busy = False
            return {"left": [image, 0]} if image % 4 == 0 else {"right": [image, 1]}

    hits = Hands(None).detect("", {"frames": 60}, lambda n: None)
    assert hits["left"] == [[f, 0] if f % 4 == 0 else None for f in range(60)]
    assert hits["right"] == [[f, 1] if f % 4 == 2 else None for f in range(60)]
    assert Model.closed == THREADS

    def cancel(n):
        if n > 20:
            raise KeyboardInterrupt
    try:
        Hands(None).detect("", {"frames": 60}, cancel)
        raise AssertionError("the cancel was lost")
    except KeyboardInterrupt:
        assert Model.closed == 2 * THREADS


def test_hands_in_batches():
    """The CUDA path: crops of many frames in one batch, each hand back on its own frame and wrist; MediaPipe when it fails.
    And the square cut around a palm: turned fingers up, its landmarks turned back onto the picture."""
    from ricardovsky.engines.pose.grip import CudaGripEstimator, GripEstimator
    from ricardovsky.engines.pose.hand_net import HandNets, anchors, palms, turned

    joints = [None] * 17
    joints[5], joints[6], joints[11], joints[12] = (100, 100), (200, 100), (100, 200), (200, 200)  # torso 100
    joints[9], joints[10] = (60, 200), (240, 200)

    class Hands(CudaGripEstimator):
        def nets(self):
            return lambda crops: [[np.full((21, 2), .5)] if crop.any() else [] for crop in crops]  # a hand in the middle

        def jobs(self, video, doc, tick):
            for f in range(0, doc["frames"], 2):
                image = np.zeros((400, 400, 3), np.uint8)
                image[:, 150:] = f % 4 == 0  # the right wrist's crop has a hand on every second posed frame
                yield f, image, [(0, 140, 120), (180, 140, 120)], joints

    hits = Hands(None).detect("", {"frames": 50, "width": 400, "height": 400}, None)
    assert hits["right"] == [[240, 200] if f % 4 == 0 else None for f in range(50)] and not any(hits["left"])

    class Broken(CudaGripEstimator):
        def nets(self):
            raise RuntimeError("CUDA out of memory")
    old, GripEstimator.detect = GripEstimator.detect, lambda self, video, doc, tick: "mediapipe"
    try:
        assert Broken(None).detect("", {}, None) == "mediapipe"
    finally:
        GripEstimator.detect = old

    # a palm lying on its side: the wrist (point 0) left, the middle knuckle (point 2) right of the centre
    centres = anchors()
    assert len(centres) == 2016
    boxes, scores = np.zeros((2016, 18)), np.zeros(2016)
    i = int(np.argmin(np.hypot(*(centres - .5).T)))
    boxes[i:i + 2, 2:4], scores[i:i + 2] = 192 * .2, (.9, .6)  # two boxes of one palm: one hand
    boxes[i:i + 2, 4], boxes[i:i + 2, 8] = -192 * .1, 192 * .1
    [palm] = palms(boxes, scores, centres)
    x, y, side, a = turned(palm)
    assert np.isclose(a, np.pi / 2) and np.isclose(side, .52) and np.isclose(x - palm[0], .1) and np.isclose(y, palm[1])
    crop = np.zeros((200, 200, 3), np.uint8)
    crop[:, round(200 * (x + .15)):] = 255  # white where the fingers point
    cut = HandNets.cut(crop, (x, y, side, a), 224)
    assert cut[:30].min() == 255 and cut[-100:].max() == 0, "fingers up"


def test_grips_require_a_measured_handle_and_distinct_hand_positions():
    from ricardovsky.engines.pose.grip import grips

    racket = {"kp": [[300, 50, .9], [200, 50, .9], [100, 50, .9], None, None]}
    hands = {"right": [110, 54], "left": [134, 52]}
    assert grips(racket, hands) == {"right": [110, 50], "left": [134, 50]}
    assert grips(racket, {**hands, "left": [134, 110]}) == {"right": [110, 50]}
    assert grips(racket, {"right": [188, 51]}) == {}
    assert grips({**racket, "tracked": True}, hands) == {}
    assert racket["kp"][2] == [100, 50, .9]


def test_app_side_never_imports_engines():
    """TLD-0015: the API and what it stands on (config, app, storage/, domain/) never load engines/ or the worker at
    module level, so the image needs no torch (app.py builds the worker's engines inside its methods)."""
    root = Path(__file__).parent.parent / "src" / "ricardovsky"
    for path in [root / "config.py", root / "app.py", *(root / "api").rglob("*.py"), *(root / "storage").rglob("*.py"),
                 *(root / "domain").rglob("*.py")]:
        for node in ast.parse(path.read_text()).body:
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                assert not name.startswith(("ricardovsky.engines", "ricardovsky.worker")), f"{path} imports {name}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
