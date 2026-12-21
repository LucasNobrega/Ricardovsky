"""Synthetic vision experiments. No weights or videos required."""
import unittest

import numpy as np

from ricardovsky.engines.ball.kalman import KalmanPicker
from ricardovsky.engines.ball.track import (
    BallisticFlightTracker,
    BallTrack,
    CourtEventClassifier,
    NearestPicker,
)
from ricardovsky.engines.racket.guided import GuidedRacketDetector, GuidedParams, region
from ricardovsky.engines.racket.yolo import WristSelector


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


if __name__ == "__main__":
    unittest.main()
