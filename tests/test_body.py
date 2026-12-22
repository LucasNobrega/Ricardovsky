"""The offline full-body fit on a synthetic player. python -m unittest tests.test_body"""
import unittest

import numpy as np

from ricardovsky.engines.racket import body
from ricardovsky.engines.racket.benchmark import predict
from ricardovsky.engines.racket.body_gaps import body_gaps, table

PLAYER = {5: (-30, -100), 6: (30, -100), 7: (-55, -65), 8: (60, -70), 9: (-40, -30), 10: (95, -60), 11: (-20, 0),
          12: (20, 0), 13: (-28, 60), 14: (26, 62), 15: (-35, 120), 16: (30, 122)}


def clip(n=31, hand="right"):
    """The player crosses the frame, leaning, bending the knees and turning until side-on, with a racket."""
    rows, dets = [], []
    for i in range(n):
        u = i / (n - 1)
        lean = .25 * np.sin(np.pi * u)
        rot = np.array([[np.cos(lean), -np.sin(lean)], [np.sin(lean), np.cos(lean)]])
        row = [None] * 17
        for j, (x, y) in PLAYER.items():
            if j in (13, 14):
                x += 25 * np.sin(np.pi * u)
            row[j] = [*(rot @ [x * np.cos(1.5 * u), y] + [400 + 150 * u, 300]).tolist(), .95]
        rows.append(row)
        wrist = np.array(row[10 if hand == "right" else 9][:2])
        t = -1.2 + 1.8 * u
        axis, side = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        points = [[*(wrist + a * axis + b * side).tolist(), .95] for a, b in ((60, 0), (30, 0), (-5, 0), (45, 10), (45, -10))]
        dets.append([[[*(wrist - 60).tolist(), *(wrist + 60).tolist()], points]])
    return {"frames": list(range(n)), "seconds": [i / 30 for i in range(n)], "fps": 30, "cuts": [], "id_switches": [],
            "hand": hand, "raw": rows, "smooth": [[p and p[:2] for p in r] for r in rows], "dets": dets}


def hide(sample, frames, joints):
    rows = {key: [list(r) for r in sample[key]] for key in ("raw", "smooth")}
    for r in rows.values():
        for f in frames:
            for j in joints:
                r[f][j] = None
    return {**sample, **rows}


def run(sample):
    none = [None] * len(sample["frames"])
    return body.fit(sample, none, none, [0, len(none)])


class BodyTests(unittest.TestCase):
    def test_parameters_rebuild_every_joint_and_the_racket(self):
        for hand in ("right", "left"):
            sample = clip(hand=hand)
            pose = np.array([[p or (np.nan, np.nan) for p in r] for r in sample["smooth"]], float)
            racket = np.array([[p[:2] for p in d[0][1]] for d in sample["dets"]])
            points = body.forward(*body.observe(pose, racket, hand), hand)
            np.testing.assert_allclose(points[:, :12], pose[:, 5:], atol=1e-6)
            np.testing.assert_allclose(points[:, 12:], racket, atol=1e-6)

    def test_trunk_rotation_carries_the_arms_but_only_leans_away_from_the_legs_pivot(self):
        sample = clip(3)
        pose = np.array([[p or (np.nan, np.nan) for p in r] for r in sample["smooth"]], float)
        x, shape = body.observe(pose, np.full((3, 5, 2), 0.), "right")
        before = body.forward(x, shape, "right")
        x[:, body.ANGLE] += .3
        after = body.forward(x, shape, "right")
        pelvis = x[:, body.PELVIS]
        for j in (5, 10, 16):  # rigid about the pelvis: distances from it are unchanged, positions are not
            a, b = before[:, j - 5], after[:, j - 5]
            np.testing.assert_allclose(np.linalg.norm(a - pelvis, axis=1), np.linalg.norm(b - pelvis, axis=1))
            self.assertGreater(np.linalg.norm(a - b, axis=1).min(), 5)

    def test_hidden_leg_arm_and_hip_are_recovered_and_marked_as_filled(self):
        sample = clip()
        for joints in ((13, 15), (7, 9), (11, 12)):
            bodies, _ = run(hide(sample, range(12, 17), joints))
            for f in range(12, 17):
                for j in joints:
                    p = bodies[f]["kp"][j - 5]
                    self.assertLess(np.linalg.norm(np.subtract(p[:2], sample["raw"][f][j][:2])), 6, (f, j))
                    self.assertEqual(bodies[f]["source"][j - 5], "filled")
            self.assertEqual(bodies[5]["source"][joints[0] - 5], "observed")

    def test_parts_never_seen_or_outside_their_observations_are_unavailable(self):
        n = 31
        legs = (13, 14, 15, 16)
        bodies, _ = run(hide(hide(clip(n), range(n), legs), range(20, n), (9,)))
        for row in bodies:
            self.assertEqual([row["kp"][j - 5] for j in legs], [None] * 4)
            self.assertIsNotNone(row["kp"][0])
        self.assertIsNotNone(bodies[19]["kp"][4])
        self.assertIsNone(bodies[25]["kp"][4])

    def test_a_close_up_without_hips_still_fits_the_arms(self):
        sample = clip()
        bodies, _ = run(hide(hide(sample, range(31), range(11, 17)), range(12, 16), (8,)))
        self.assertEqual(bodies[14]["kp"][6:], [None] * 6)
        self.assertLess(np.linalg.norm(np.subtract(bodies[14]["kp"][3][:2], sample["raw"][14][8][:2])), 6)

    def test_no_body_without_a_trunk_and_no_fit_across_it(self):
        bodies, _ = run(hide(clip(), range(10, 14), range(5, 17)))
        self.assertEqual(bodies[10:14], [None] * 4)
        self.assertTrue(bodies[9] and bodies[14])

    def test_racket_through_a_gap_and_never_across_a_missing_wrist(self):
        sample = clip()
        out = predict(sample, (12, 17), body=True)["body"]
        for f in range(12, 17):
            self.assertLess(np.linalg.norm(np.subtract(out[f]["kp"][0][:2], sample["dets"][f][0][1][0][:2])), 5)
            self.assertEqual(out[f]["source"][0], "filled")
        broken = predict(hide(sample, range(14, 16), (10,)), (12, 18), body=True)["body"]
        self.assertEqual(broken[12:18], [None] * 6)

    def test_gap_report_hides_joints_from_both_methods(self):
        report = body_gaps(clip(61), lengths=(5,))
        self.assertEqual(set(report), {"arms", "legs", "trunk"})
        for rows in report.values():
            self.assertEqual(len(rows["5"]["body"]), len(rows["5"]["line"]))
            self.assertGreater(len(rows["5"]["body"]), 0)
            self.assertLess(np.median(rows["5"]["body"]), .1)
        self.assertIn("| legs | 5 |", table(report))
