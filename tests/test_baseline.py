"""Detection baseline at the worker boundary, without weights or a GPU."""
import unittest
from unittest.mock import patch

import numpy as np

from ricardovsky import config
from ricardovsky.app import App
from ricardovsky.storage.data_dir import DataDir
from tests.test_objects import held_swing


class BaselineTests(unittest.TestCase):
    def setUp(self):
        settings = config.Settings.read("/dev/null", {})
        mocked = patch.object(config, "load", return_value=settings)
        mocked.start()
        self.addCleanup(mocked.stop)
        self.steps = App(DataDir(".")).steps()

    def test_switching_pipeline_restores_original_strategies(self):
        app = App(DataDir("."))
        baseline = app.steps(pipeline="baseline")
        motion = app.steps(pipeline="motion")
        self.assertEqual(baseline["pose"].pipeline.smoother.name, "measured")
        self.assertEqual(baseline["objects"].ball["picker"].name, "confidence")
        self.assertEqual(baseline["objects"].racket["tracker"].name, "measured")
        self.assertEqual(motion["pose"].pipeline.smoother.name, "savitzky_golay")
        self.assertEqual(motion["objects"].ball["picker"].name, "nearest")
        self.assertEqual(motion["objects"].racket["tracker"].name, "held")
        near, pose, _ = held_swing()
        for steps, expected in [(motion, pose[0][10]), (baseline, near[0][1][2][:2])]:
            tracker = steps["objects"].racket["tracker"]
            out = tracker.track(near, pose, "right", 25)
            self.assertEqual(out[0]["kp"][2][:2], expected)
        self.assertEqual(baseline["objects"].racket["tracker"].name, "measured")

    def pose(self, **overrides):
        return App(DataDir(".")).pipeline().pose(**overrides)

    def test_pose_every_frame_preserves_gaps(self):
        pipe = self.pose(max_fps=0)
        boxes = {0: {0: (40, 40, 20, 30), 2: (20, 20, 40, 40)}, 1: {0: (20, 20, 40, 40)}}
        kp = {(i, f): np.array([[10 + i, 20, .9]] * 17) for i in boxes for f in boxes[i]}
        with patch.object(pipe, "probe", return_value=(120, 3, 100, 100)), patch.object(
                pipe.estimator, "track", return_value=(boxes, kp, 3)), patch.object(pipe.estimator, "version", return_value="test"):
            doc, *_ = pipe.run("clip")
        self.assertEqual(doc["params"]["stride"], 1)
        self.assertEqual([row[0] for row in doc["smooth"]], [[11, 20], None, [10, 20]])
        self.assertEqual(doc["raw"][0][0], [11, 20, .9])
        self.assertEqual(list(map(len, doc["detections"])), [2, 0, 1])
        self.assertEqual(doc["detections"][0][0]["kp"][0], [10, 20, .9])

    def test_a_larger_bystander_is_never_taken_for_the_player(self):
        """#111: a coach nearer the camera walks in and stays, 25 fps. The indices within a frame mean nothing."""
        def player(f, h=200):
            return 400 + 100 * np.sin(f / 15), 500, h * (.4 + .2 * (f % 20 > 9)), h
        rows = {f: [player(f)] for f in range(200) if not 100 <= f < 103}  # hidden for three frames
        rows |= {f: [player(f)] for f in range(240, 300)}  # gone from 200 to 239, then back
        for f in range(20, 300):
            rows.setdefault(f, []).insert(f % 2, (900, 520, 140, 300))
        for f in range(280, 400):  # a cross-fade to a shot from farther away, without the coach
            rows.setdefault(f, []).append((1500, 400, *player(f, 80)[2:]))
        boxes = {}
        for f, row in rows.items():
            for i, box in enumerate(row):
                boxes.setdefault(i, {})[f] = box
        chosen, switches = self.pose().stitcher.stitch(boxes, 25)
        heights = [boxes[chosen[f]][f][3] if f in chosen else None for f in range(400)]
        self.assertEqual(heights, [200] * 100 + [None] * 3 + [200] * 97 + [None] * 40 + [200] * 60 + [80] * 100)
        self.assertEqual(len(switches), 2)
        by_size = self.pose(automatic="frame").stitcher.stitch(boxes, 25)[0]
        self.assertEqual({boxes[by_size[f]][f][3] for f in range(20, 300)}, {300})

    def test_picked_player_uses_ids_without_filling_missing_joints(self):
        pipe = self.pose(max_fps=0)
        picked = pipe.picked
        boxes = {8: {0: (30, 30, 10, 10), 2: (31, 30, 10, 10)}, 9: {0: (80, 80, 30, 30)}}
        kp = {(i, f): np.array([[i, 20, .9]] * 17) for i in boxes for f in boxes[i]}
        with patch.object(picked, "probe", return_value=(120, 3, 100, 100)), patch.object(
                picked.estimator, "track", return_value=(boxes, kp, 3)), patch.object(picked.estimator, "version", return_value="test"):
            doc, *_ = pipe.run("clip", picks={"near": [(0, 30, 30)]})
        self.assertEqual(doc["params"]["stride"], 1)
        self.assertEqual([row[0] for row in doc["smooth"]], [[8, 20], None, [8, 20]])

    def test_fast_video_is_posed_on_every_second_frame(self):
        """TLD-0040: raw holds the measurements, smooth the straight line between two of them, unless it is someone else."""
        pipe = self.pose(automatic="frame")
        body = np.column_stack([np.arange(17.) * 4, np.arange(17.) * 10, np.full(17, .9)])
        x = {0: 100, 1: 110, 3: 130, 4: 900}  # samples of a 60 fps video: 2 unseen, 4 another person
        boxes = {0: {f: (v, 80, 60, 160) for f, v in x.items()}}
        kp = {(0, f): body + [v, 0, 0] for f, v in x.items()}
        kp[0, 1][10, 2] = .1  # a wrist not trusted: no line from it
        with patch.object(pipe, "probe", return_value=(60, 10, 1920, 1080)), patch.object(
                pipe.estimator, "track", return_value=(boxes, kp, 5)) as track, patch.object(
                pipe.estimator, "version", return_value="test"):
            doc, *_ = pipe.run("clip")
        self.assertEqual(track.call_args.kwargs["stride"], 2)
        self.assertEqual(doc["params"]["stride"], 2)
        self.assertEqual([r[0] and r[0][0] for r in doc["smooth"]], [100, 105, 110, None, None, None, 130, None, 900, None])
        self.assertEqual([r[0] and r[0][0] for r in doc["raw"]], [100, None, 110, None, None, None, 130, None, 900, None])
        self.assertIsNone(doc["smooth"][1][10])
        self.assertEqual(list(map(len, doc["detections"])), [1, 0, 1, 0, 0, 0, 1, 0, 1, 0])
        self.assertEqual(App(DataDir(".")).pipeline().coordinates(doc), doc["smooth"])

    def test_ball_and_racket_between_measurements_are_marked_estimates(self):
        step = self.steps["objects"]
        self.assertEqual([step.pipeline.stride(f) for f in (25, 30, 50, 60, 120)], [1, 1, 2, 2, 4])
        candidates = {0: [(100, 100, .8)], 2: [(120, 110, .6)], 4: [(900, 110, .7)], 8: [(910, 100, .7)]}
        shots = [(0, 8, None), (8, 10, None)]
        with patch.object(step.ball["detector"], "weights", return_value=None), patch.object(
                step.ball["detector"], "detect", return_value=(candidates, 10, 60, (1280, 720))) as detect, patch(
                "ricardovsky.worker.steps.follow", return_value=[(0, 8, 0), (8, 10, 1)]):
            ball = step.ball_track("clip", shots, [], None, 2)
        self.assertEqual(detect.call_args.kwargs["stride"], 2)
        kp = np.array([[50, 0, .9], [50, 30, .9], [50, 60, .8], [40, 15, .9], [60, 15, .9]])
        rows = [{"box": [50 + 5 * f, 30, 20, 60], "kp": (kp + [5 * f, 0, 0]).tolist(), "tracked": False} if f in (0, 2, 6, 8)
                else None for f in range(10)]
        rackets = step.racket["tracker"].between(rows, 2, ball["cuts"])
        doc = step.document("clip", {**ball, "raw_racket": [[] for _ in rows]}, rackets, step.data.models / "test.pt")
        self.assertEqual(doc["ball"][:3], [[100, 100, .8], [110, 105, None], [120, 110, .6]])
        self.assertEqual([f for f, p in enumerate(doc["ball"]) if p], [0, 1, 2, 4, 8])  # 2 to 4 is too far, 8 a new shot
        self.assertEqual(doc["ball_fill"], [1])
        self.assertEqual([f for f, r in enumerate(doc["racket"]) if r], [0, 1, 2, 6, 8])
        self.assertTrue(doc["racket"][1]["tracked"])
        self.assertEqual(doc["racket"][1]["kp"][2], [55, 60, .8])
        self.assertEqual(doc["racket"][1]["box"], [55, 30, 20, 60])
        self.assertEqual(doc["params"]["stride"], 2)

    def test_ball_net_still_reads_consecutive_frames(self):
        import tempfile

        import cv2

        from ricardovsky.engines.ball import tracknet_model

        rng, seen = np.random.default_rng(0), {}
        with tempfile.TemporaryDirectory() as tmp:
            out = cv2.VideoWriter(f"{tmp}/clip.avi", cv2.VideoWriter_fourcc(*"MJPG"), 60, (64, 36))
            for _ in range(20):
                out.write(rng.integers(0, 255, (36, 64, 3), np.uint8))
            out.release()
            for k in (1, 2):
                seen[k] = []

                def heatmaps(model, inputs, k=k):
                    seen[k] += [x.numpy() for x in inputs]
                    return np.zeros((len(inputs), 288, 512), np.float32)
                with patch.object(tracknet_model, "load", return_value=(None, "cpu")), patch.object(
                        tracknet_model, "heatmaps", heatmaps):
                    _, frames, *_ = self.steps["objects"].ball["detector"].detect(f"{tmp}/clip.avi", None, stride=k)
                self.assertEqual(frames, 20)
        self.assertEqual((len(seen[1]), len(seen[2])), (20, 10))
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(seen[1][::2], seen[2])))

    def test_config_selects_a_registered_pipeline(self):
        for key, value, expected in [("PIPELINE", "motion", "motion"), ("MOTION_CORRECTIONS", "false", "baseline")]:
            settings = config.Settings.read("/dev/null", {f"RICARDOVSKY_WORKER_{key}": value})
            with patch.object(config, "load", return_value=settings):
                self.assertEqual(App(DataDir(".")).pipeline().name, expected)
        with self.assertRaisesRegex(config.ConfigError, "worker.pipeline"):
            App(DataDir(".")).steps(pipeline="missing")

    def test_colour_candidate_does_not_require_motion(self):
        import cv2

        from ricardovsky.engines.ball.colour import ColourTrack

        frame = np.zeros((288, 512, 3), np.uint8)
        cv2.circle(frame, (200, 140), 8, (35, 230, 185), -1)
        baseline, temporal = self.steps["objects"].ball["detector"].colour_type(), ColourTrack()
        baseline.add(1, frame)
        temporal.add(1, frame)
        self.assertEqual(baseline.merge({}, (1, 1))[1][0][:2], (200, 140))
        self.assertFalse(temporal.merge({}, (1, 1)))

    def test_all_candidates_survive_and_no_gap_is_filled(self):
        step = self.steps["objects"]
        candidates = {0: [(1, 2, .4), (9, 8, .8)], 2: [(5, 6, .7)]}
        with patch.object(step.ball["detector"], "weights", return_value=None), patch.object(
                step.ball["detector"], "detect", return_value=(candidates, 3, 25, (1280, 720))):
            ball = step.ball_track("clip", [], [], None)
        near, pose, _ = held_swing()
        with patch.object(step.racket["detector"], "detect", return_value=[[near[0]], [], [near[2]]]):
            rackets = step.rackets("clip", None, [pose[0], pose[1], [None]*17], "right", ball, [], None)
        doc = step.document("clip", ball, rackets, step.data.models / "test.pt")
        self.assertEqual(doc["ball"], [[9, 8, .8], None, [5, 6, .7]])
        self.assertEqual(doc["raw"]["ball"][0], candidates[0])
        self.assertEqual(doc["raw"]["racket"][2][0]["kp"], near[2][1])
        self.assertEqual(doc["racket"][0]["kp"], near[0][1])
        self.assertEqual(doc["racket"][1:], [None, None])
        self.assertEqual(doc["ball_fill"], [])
        self.assertEqual(doc["racket"][0]["geometry"]["status"], "valid")
        self.assertEqual(doc["params"]["pipeline"], "baseline")
        step.racket["validator"] = App(DataDir(".")).engines("racket", validator="off")["validator"]
        unchecked = step.document("clip", ball, rackets, step.data.models / "test.pt")
        self.assertNotIn("geometry", unchecked["racket"][0])
        self.assertNotIn("geometry", unchecked["raw"]["racket"][0][0])

    def test_foreshortened_head_can_extend_past_tip_and_base(self):
        from ricardovsky.engines.racket.geometry import validate

        # David Ferrer, Indian Wells 2013, frame 1094.
        kp = [[1501.1, 472.4, 1], [1451.6, 550.6, 1], [1400.5, 631.4, 1],
              [1467.7, 438.2, 1], [1477, 585.4, 1]]
        self.assertEqual(validate(kp)["status"], "valid")
        self.assertEqual(validate([*kp[:3], kp[4], kp[3]])["status"], "valid")
        self.assertIn("sides outside head", validate([*kp[:3], [1410, 590, 1], [1440, 620, 1]])["issues"])

    def test_geometry_reports_without_rewriting(self):
        from ricardovsky.engines.racket.geometry import validate
        kp = [[10, 0, 1], [10, 40, 1], [10, 90, 1], [0, 20, 1], [20, 20, 1]]
        self.assertEqual(validate(kp)["status"], "valid")
        for i, point in [(1, [30, 40, 1]), (1, [10, 110, 1]), (2, kp[0]), (3, [15, 20, 1])]:
            edited = kp.copy()
            edited[i] = point
            self.assertEqual(validate(edited)["status"], "invalid")
            self.assertEqual(edited[i], point)
        self.assertEqual(validate([*kp[:2], [10, 90, .1], *kp[3:]])["status"], "unknown")
