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
        np.testing.assert_allclose(out[5]["kp"][2][:2], [100, 105], atol=1)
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

    def test_rigid_fit_handles_swapped_sides_and_a_weak_tip_in_foreshortening(self):
        clip = swing()
        points = clip["dets"][5][0][1]
        for p in points:
            p[1] = 100 + (p[1] - 100) * .6
        points[0] = [20, 90, .05]
        points[3], points[4] = points[4], points[3]
        out = predict(clip, rigid=True)
        fit = out["rigid"][5]
        self.assertIn("joint", out)
        np.testing.assert_allclose(fit["kp"][0][:2], [100, 64], atol=3)
        self.assertLess(fit["kp"][3][0], fit["kp"][4][0])
        self.assertEqual(fit["measured_butt"], [100, 103])
        self.assertFalse(fit["face_ambiguous"])
        self.assertGreater(fit["correction_px"][3], 17)

    def test_edge_on_face_does_not_claim_a_side_orientation(self):
        clip = swing()
        pts = clip["dets"][5][0][1]
        pts[3] = pts[4] = [100, 55, .9]
        mid = predict(clip, rigid=True)["rigid"][5]
        self.assertTrue(mid["face_ambiguous"])
        self.assertIsNone(mid["kp"][3])
        self.assertIsNone(mid["kp"][4])
        np.testing.assert_allclose(mid["kp"][0][:2], [100, 40], atol=1)

    def test_long_projection_has_lower_support_and_does_not_cross_discontinuous_poses(self):
        clip = swing(25)
        out = predict(clip, (1, 24), joint=True)["joint"]
        self.assertEqual(out[12]["source"][0], "projected")
        self.assertGreater(out[12]["uncertainty_px"][0], out[2]["uncertainty_px"][0])
        clip["raw"][8:16] = clip["smooth"][8:16] = [None] * 8
        broken = predict(clip, (1, 24), joint=True)["joint"]
        self.assertIsNone(broken[12])

    def test_compare_uses_same_masks_counts_clean_changes_and_censors_unknowns(self):
        from ricardovsky.engines.racket.benchmark import run
        clip = swing()
        labels = {i: [{"box": [40, 20, 160, 140], "points": [[x, y, 2] for x, y, _ in row[0][1]]}]
                  for i, row in enumerate(clip["dets"])}
        result = run(clip, labels, trial_id="3-8", compare=True)
        self.assertEqual(result["trials"][0]["id"], "3-8")
        self.assertIsNone(result["replay"]["raw"][5])
        for name in ("held", "joint", "rigid"):
            self.assertEqual(result["summary"]["5"][name]["targets"], 5)
            self.assertEqual(result["paired"]["5"][name]["tip_px"]["n"], 5)
            self.assertEqual(result["paired"]["5"][name]["recovery_frames"], 0)
            self.assertEqual(result["paired"]["unmasked"][name]["clean"], 11)
            self.assertIsNone(result["paired"]["unmasked"][name]["contact_ms"])
        self.assertIsNone(result["wrong_player_frames"])
        self.assertGreater(result["peak_rss_mb"], 0)

    def test_manual_contact_offset_and_verified_identity_use_only_reviewed_samples(self):
        from ricardovsky.engines.racket.benchmark import run
        clip = swing()
        clip["people"] = [[0, 5, 0], [6, 10, 1]]
        # The largest motion of the tip is the step ending on frame 5.
        clip["dets"][5][0][1][0][:2] = [106, 40]
        strokes = [{"start_s": 0, "end_s": .3, "contact_s": .2}]
        report = run(clip, {}, compare=True, contacts=strokes, identities={0: 0, 6: 0})
        self.assertEqual(report["wrong_player_frames"], 1)
        self.assertEqual(report["reviewed_player_frames"], 2)
        self.assertAlmostEqual(report["paired"]["unmasked"]["held"]["contact_ms"], 1000/30)

    def test_invalid_times_abort_the_fit_before_emitting_a_track(self):
        clip = swing()
        clip["seconds"][3] = clip["seconds"][2]
        with self.assertRaisesRegex(ValueError, "sample times"):
            predict(clip, joint=True)

    def test_degenerate_tip_inside_a_valid_swing_cannot_collapse_the_fit(self):
        clip = swing()
        clip["dets"][5][0][1][0] = [100, 100, .95]
        result = predict(clip, rigid=True)
        for method in ("joint", "rigid"):
            self.assertEqual(result[method][5]["source"][0], "filled")
            np.testing.assert_allclose(result[method][5]["kp"][0][:2], [100, 40], atol=2)
