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
        with patch.object(config, "load", return_value=config.Settings.read("/dev/null", {})):
            self.steps = App(DataDir(".")).steps()

    def test_pose_every_frame_preserves_gaps(self):
        pipe = self.steps["pose"].pipeline
        boxes = {0: {0: (40, 40, 20, 30), 2: (20, 20, 40, 40)}, 1: {0: (20, 20, 40, 40)}}
        kp = {(i, f): np.array([[10 + i, 20, .9]] * 17) for i in boxes for f in boxes[i]}
        with patch.object(pipe, "probe", return_value=(120, 3, 100, 100)), patch.object(
                pipe.estimator, "detect", return_value=(boxes, kp, 3)), patch.object(pipe.estimator, "version", return_value="test"):
            doc, *_ = pipe.run("clip")
        self.assertEqual(doc["params"]["stride"], 1)
        self.assertEqual([row[0] for row in doc["smooth"]], [[11, 20], None, [10, 20]])
        self.assertEqual(doc["raw"][0][0], [11, 20, .9])
        self.assertEqual(list(map(len, doc["detections"])), [2, 0, 1])
        self.assertEqual(doc["detections"][0][0]["kp"][0], [10, 20, .9])

    def test_colour_candidate_does_not_require_motion(self):
        import cv2

        from ricardovsky.engines.ball.colour import ColourTrack

        frame = np.zeros((288, 512, 3), np.uint8)
        cv2.circle(frame, (200, 140), 8, (35, 230, 185), -1)
        baseline, temporal = ColourTrack(), ColourTrack()
        baseline.add_frame(1, frame)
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
