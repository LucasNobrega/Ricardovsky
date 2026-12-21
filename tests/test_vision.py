"""Synthetic vision experiments. No weights or videos required."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ricardovsky import config
from ricardovsky.app import App
from ricardovsky.engines.ball.kalman import KalmanPicker
from ricardovsky.engines.ball.track import (
    BallisticFlightTracker,
    BallTrack,
    CourtEventClassifier,
    NearestPicker,
)
from ricardovsky.engines.pose.smooth import AdaptiveSmoother, SavitzkyGolaySmoother
from ricardovsky.engines.racket.guided import GuidedParams, GuidedRacketDetector, region
from ricardovsky.engines.racket.yolo import WristSelector
from ricardovsky.storage.data_dir import DataDir


class ConfigurationTests(unittest.TestCase):
    def test_worker_records_algorithms_and_marks_fills(self):
        settings = config.Settings.read(Path(__file__).parents[1] / "ricardovsky.example.toml", {
            "RICARDOVSKY_POSE_SMOOTHER": "adaptive", "RICARDOVSKY_RACKET_DETECTOR": "guided",
            "RICARDOVSKY_BALL_PICKER": "kalman", "RICARDOVSKY_BALL_TRACKER": "ballistic",
        })
        with patch.object(config, "load", return_value=settings):
            steps = App(DataDir(".")).steps()
        self.assertEqual(steps["pose"].pipeline.smoother.name, "adaptive")
        objects = steps["objects"]
        candidates = BallTests.flight()
        del candidates[9]
        with patch.object(objects.ball["detector"], "weights", return_value=None), patch.object(
                objects.ball["detector"], "detect", return_value=(candidates, 28, 25, (1000, 600))):
            result = objects.ball_track("fixture", [], [], None)
        doc = objects.document("fixture", result, None, None)
        self.assertEqual(doc["params"]["ball_picker"]["name"], "kalman")
        self.assertEqual(doc["params"]["ball_tracker"], "ballistic")
        self.assertEqual(doc["params"]["racket_detector"]["name"], "guided")
        self.assertEqual(doc["ball_fill"], [9])
        self.assertIsNone(doc["ball"][9][2])
        self.assertEqual(doc["ball"][8][2], .85)


class GuidedTests(unittest.TestCase):
    def setUp(self):
        self.joints = [None] * 17
        self.joints[8], self.joints[10] = [490, 300], [530, 300]
        self.image = np.zeros((720, 1280, 3), np.uint8)
        self.detector = GuidedRacketDetector()

    def test_coordinates_and_scale(self):
        sizes = []

        def predict(image, size):
            sizes.append((image.shape, size))
            return [([150, 140, 40, 60], [[140, 140, .9]] * 5)]

        found = self.detector.frame(predict, self.image, self.joints, "right", WristSelector())
        self.assertEqual(sizes, [((280, 280, 3), 448)])
        box, kp = found[0]
        self.assertEqual(box, [540, 300, 40, 60])
        self.assertEqual(kp, [[530, 300, .9]] * 5)
        self.joints[8] = [430, 300]
        self.assertEqual(region(self.joints, None, 1280, 720, GuidedParams())[-1], 960)
        self.joints[7], self.joints[9] = [40, 45], [5, 45]
        self.assertEqual(tuple(region(self.joints, "left", 1280, 720, GuidedParams())[:2]), (0, 0))

    def test_retry_and_fallback(self):
        sizes = []

        def predict(image, size):
            sizes.append(size)
            return [([10, 10, 10, 10], [[10, 10, .5]] * 5)]

        for hand in ("right", "left"):
            found = self.detector.frame(predict, self.image, self.joints, hand, WristSelector())
            self.assertEqual(found[0][0][0], 10)
        self.assertEqual(sizes, [448, 960, 960])


class BallTests(unittest.TestCase):
    @staticmethod
    def flight():
        return {f: [(100 + 25*f, 180 + .25*f*f, .85)] for f in range(28)}

    def test_distraction_and_occlusion(self):
        cands = self.flight()
        del cands[9], cands[10]
        cands[11].insert(0, (320, 204, .95))
        cands[17] = [(50, 50, .99)]
        self.assertEqual(NearestPicker().pick(cands, 25, 1000)[11][0], 320)
        picks = KalmanPicker().pick(cands, 25, 1000)
        self.assertEqual(picks[11][0], 375)
        self.assertNotIn(17, picks)
        self.assertNotIn(9, picks)
        tracker = BallTrack(BallisticFlightTracker(), CourtEventClassifier())
        track, filled, _, _ = tracker.clean({f: d[:2] for f, d in picks.items()}, 30, 25, 1000)
        self.assertEqual(filled, [9, 10, 17])
        for f in filled:
            np.testing.assert_allclose(track[f], self.flight()[f][0][:2])
        self.assertIsNone(track[-1])

    def test_resets(self):
        cands = self.flight()
        for f in range(8, 10):
            del cands[f]
        cands[10].append((850, 100, .99))
        self.assertEqual(KalmanPicker().pick(cands, 25, 1000, cuts=[9])[10][0], 850)
        dets = {f: rows[0][:2] for f, rows in cands.items() if not 15 <= f <= 21}
        track, filled, _, _ = BallTrack(BallisticFlightTracker(), CourtEventClassifier()).clean(
            dets, 28, 25, 1000, cuts=[9])
        self.assertEqual(filled, [])
        self.assertIsNone(track[8])
        self.assertIsNone(track[17])

    def test_direction_change(self):
        cands = self.flight()
        for f in range(13, 28):
            cands[f] = [(400 - (f - 12)*30, 216 + (f - 12)*10, .9)]
        picks = KalmanPicker().pick(cands, 25, 1000)
        self.assertEqual(picks[13], cands[13][0])
        self.assertEqual(picks[14], cands[14][0])
        self.assertEqual(picks[24], cands[24][0])


class AdaptiveTests(unittest.TestCase):
    @staticmethod
    def player():
        raw = np.full((80, 17, 3), np.nan)
        raw[:, 6] = [200, 200, .95]
        raw[:, 12] = [200, 300, .95]
        raw[:, 8] = [240, 200, .95]
        raw[:, 10] = [290, 200, .95]
        return raw

    def test_extreme_extension_and_gaps(self):
        raw = self.player()
        raw[12, 10, 0] = 900
        raw[24:36, 10] = np.nan
        raw[39:41, 10] = np.nan
        raw[41:, :, 0] += 300
        raw[60:70, 10, 0] = 540  # genuine shortening in projection
        before = raw.copy()
        out = AdaptiveSmoother().smooth(raw, 25, [41])
        np.testing.assert_equal(raw, before)
        self.assertAlmostEqual(out[12, 10, 0], 290)
        self.assertTrue(np.isnan(out[24:36, 10]).all() and np.isnan(out[39:41, 10]).all())
        self.assertAlmostEqual(out[65, 10, 0], 540)
        self.assertTrue(np.isnan(out[:, 9]).all())

    def test_motion_and_stride(self):
        raw = self.player()
        raw[1::2] = np.nan
        raw[::2, 10, 0] += 20 * np.exp(-((np.arange(0, 80, 2)-40)/1.5)**2)
        base = SavitzkyGolaySmoother().smooth(raw, 60)
        out = AdaptiveSmoother().smooth(raw, 60)
        self.assertGreater(out[40, 10, 0], base[40, 10, 0])
        self.assertTrue(np.isfinite(out[39:42, 10]).all())
        self.assertTrue(np.isnan(out[-1]).all())


if __name__ == "__main__":
    unittest.main()
