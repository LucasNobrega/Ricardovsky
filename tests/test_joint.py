"""Exercises the offline tracker through masked selection and the public replay interface."""
import math
import unittest

import numpy as np

from ricardovsky.engines.racket.benchmark import predict


def swing(n=11):
    arm = [None] * 17
    arm[6], arm[8], arm[10] = [40, 130], [100, 130], [100, 100]
    raw = [p + [.96] if p else None for p in arm]
    dets = []
    for i in range(n):
        theta = .18 * (i - 5)
        c, s = math.cos(theta), math.sin(theta)
        points = [[100 + c*x - s*y, 100 + s*x + c*y, .97]
                  for x, y in [(0, -60), (0, -30), (0, 5), (-10, -45), (10, -45)]]
        dets.append([[[100, 80, 100, 100], points]])
    return {"frames": list(range(n)), "cuts": [], "id_switches": [], "fps": 30, "hand": "right",
            "seconds": [i / 30 for i in range(n)], "smooth": [arm]*n, "raw": [raw]*n, "dets": dets}


class JointTests(unittest.TestCase):
    def test_bracketed_turn_keeps_the_butt_separate_from_the_pivot(self):
        clip = swing()
        out = predict(clip, (3, 8), joint=True)["joint"]
        self.assertEqual(out[5]["source"][0], "filled")
        np.testing.assert_allclose(out[5]["kp"][0][:2], [100, 40], atol=1)
        np.testing.assert_allclose(out[5]["kp"][2][:2], out[5]["arm"][2])
        np.testing.assert_allclose(out[5]["handle_estimate"][:2], [100, 105], atol=1)
        self.assertGreater(out[5]["uncertainty_px"][0], out[0]["uncertainty_px"][0])
        self.assertIsNone(out[5]["correction_px"][0])
        self.assertEqual(out[0]["source"][0], "observed")
        clip["dets"][5] = []
        self.assertEqual(out, predict(clip, (3, 8), joint=True)["joint"])

    def test_cuts_and_switches_require_local_support_in_both_directions(self):
        clip = swing()
        clip["cuts"], clip["id_switches"] = [3], [7]
        out = predict(clip, (2, 9), joint=True)["joint"]
        self.assertEqual(out[2:9], [None] * 7)
        self.assertIsNotNone(out[9])
        clip["dets"][1] = []
        self.assertIsNotNone(predict(clip, (2, 9), joint=True)["joint"][0])

    def test_low_confidence_outlier_is_corrected_without_flattening_a_fast_turn(self):
        clip = swing()
        bad = clip["dets"][5][0][1][0]
        bad[:] = [175, 39, .35]
        out = predict(clip, joint=True)["joint"]
        self.assertEqual(out[5]["source"][0], "corrected")
        self.assertLess(math.dist(out[5]["kp"][0][:2], [100, 40]), 5)
        clip = swing()
        clip["dets"][5][0][1][0][:] = [150, 67, .99]
        fast = predict(clip, joint=True)["joint"]
        self.assertLess(math.dist(fast[5]["kp"][0][:2], [150, 67]), 4)

    def test_no_evidence_for_a_point_means_unavailable_not_zero(self):
        from ricardovsky.engines.racket.benchmark import score
        clip = swing()
        for row in clip["dets"]:
            row[0][1][4] = [0, 0, .01]
        out = predict(clip, joint=True)["joint"]
        self.assertIsNone(out[5]["kp"][4])
        self.assertEqual(out[5]["source"][4], "unavailable")
        obj = {"box": [50, 20, 150, 120], "points": [None]*4 + [[110, 55, 2]]}
        self.assertEqual(score(clip, {5: [obj]}, out, [5])["pck"], 0)

    def test_a_lone_wrist_or_coincident_tip_cannot_define_a_swing(self):
        clip = swing()
        for frame in clip["dets"]:
            frame[0][1][0] = [100, 100, .9]
        self.assertEqual(predict(clip, joint=True)["joint"], [None]*11)
        clip = swing()
        clip["smooth"][0][6] = clip["raw"][0][6] = None
        self.assertEqual(predict(clip, joint=True)["joint"], [None]*11)
