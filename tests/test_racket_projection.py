"""Single-frame rigid racket projection, using independent camera poses."""
import unittest

import cv2
import numpy as np

from ricardovsky.domain.racket_projection import fit

FERRER = [[1501.1, 472.4], [1451.6, 550.6], [1400.5, 631.4], [1467.7, 438.2], [1477, 585.4]]


class RigidProjection(unittest.TestCase):
    def test_known_cameras(self):
        model = np.array([[0, -.17, 0], [0, .17, 0], [0, .515, 0], [-.13, 0, 0], [.13, 0, 0]])
        for rotation, focal in [([0., 0., 1.57], 1500), ([.7, .35, 1.3], 2500), ([.1, 1.48, .1], 900)]:
            camera = np.array([[float(focal), 0, 960], [0, focal, 540], [0, 0, 1]])
            translation = np.array([.11, -.13, 3.])
            points = cv2.projectPoints(model, np.array(rotation), translation, camera, None)[0].reshape(-1, 2)
            result = fit(points, 1920, 1080, focal)
            self.assertLess(result["error"], .01)
            np.testing.assert_allclose(result["translation"], translation, atol=.001)
            np.testing.assert_allclose(result["rotation"], cv2.Rodrigues(np.array(rotation))[0], atol=.001)
            self.assertFalse(np.allclose(result["front"], result["back"]))

    def test_indian_wells_frame_1094(self):
        for points in (FERRER, FERRER[:3] + FERRER[3:][::-1]):
            result = fit(points, 1920, 1080, 1920)
            self.assertLess(result["error"], 5)
            self.assertTrue(result["ambiguous"])
            self.assertGreater(result["translation"][2], 0)

    def test_unusable_views(self):
        for pts in ([[4, 5]]*5, [[i*30, 100] for i in range(5)], FERRER[:4],
                    [*FERRER[:4], [100, 50]]):
            self.assertIsNone(fit(pts, 1920, 1080, 1920))
