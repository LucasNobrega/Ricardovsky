"""Synthetic vision experiments. No weights or videos required."""
import unittest

import numpy as np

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


if __name__ == "__main__":
    unittest.main()
