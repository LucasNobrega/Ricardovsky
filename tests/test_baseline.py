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

    def test_pose_every_frame_preserves_gaps(self):
        pipe = self.steps["pose"].pipeline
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

    def test_picked_player_uses_ids_without_filling_missing_joints(self):
        pipe = self.steps["pose"].pipeline
        picked = pipe.picked
        boxes = {8: {0: (30, 30, 10, 10), 2: (31, 30, 10, 10)}, 9: {0: (80, 80, 30, 30)}}
        kp = {(i, f): np.array([[i, 20, .9]] * 17) for i in boxes for f in boxes[i]}
        with patch.object(picked, "probe", return_value=(120, 3, 100, 100)), patch.object(
                picked.estimator, "track", return_value=(boxes, kp, 3)), patch.object(picked.estimator, "version", return_value="test"):
            doc, *_ = pipe.run("clip", picks={"near": [(0, 30, 30)]})
        self.assertEqual(doc["params"]["stride"], 1)
        self.assertEqual([row[0] for row in doc["smooth"]], [[8, 20], None, [8, 20]])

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
