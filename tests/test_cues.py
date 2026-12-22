"""Public offline cue experiments on known motions."""
import unittest

from tests.test_joint import swing


def control():
    clip = swing()
    clip["raw"] = [list(row) for row in clip["raw"]]
    for i in range(3, 7):
        clip["raw"][i][7] = [130, 110, .95]
        clip["raw"][i][9] = [103, 85, .95]
    clip["raw"][6][9] = [150, 55, .95]
    labels = {i: [{"box": [40, 20, 160, 140], "points": [[x, y, 2] for x, y, _ in d[0][1]]}]
              for i, d in enumerate(clip["dets"])}
    return clip, labels


class CueTests(unittest.TestCase):
    def test_support_is_soft_and_releases_without_switching_the_dominant_wrist(self):
        from ricardovsky.engines.racket.cues import experiment
        clip, labels = control()
        r = experiment(clip, labels, {"stroke": "backhand", "support": True}, (3, 8))
        self.assertIn(5, r["support"])
        self.assertNotIn(6, r["support"])
        self.assertEqual(r["pivot_changes"], 0)
        self.assertGreater(r["refined"][5]["kp"][0][0], r["joint"][5]["kp"][0][0])
        self.assertEqual(r["refined"][6], r["joint"][6])
        self.assertEqual(r["scores"]["refined"]["targets"], 5)

    def test_toss_forehand_hidden_hand_and_transient_crossing_leave_the_fit_alone(self):
        from ricardovsky.engines.racket.cues import experiment
        clip, labels = control()
        for stroke in ("forehand", "serve", "one_handed_backhand"):
            r = experiment(clip, labels, {"stroke": stroke, "support": True}, (3, 8))
            self.assertEqual(r["joint"], r["refined"])
        clip["raw"][3][9] = None
        clip["raw"][4][9] = [100, 100, .99]
        r = experiment(clip, labels, {"stroke": "backhand", "support": True}, (3, 8))
        self.assertFalse(r["support"])

    def test_contact_requires_two_flights_and_rejects_bounces_practice_and_near_misses(self):
        from ricardovsky.engines.racket.cues import experiment
        clip, labels = control()
        opts = {"contact": True}
        clip["ball"] = [[104 + 12*abs(i-5), 55, .95] for i in range(11)]
        clip["ball"][5] = None
        result = experiment(clip, labels, opts, (3, 8))
        self.assertEqual(result["contact"]["frame"], 5)
        self.assertLessEqual(result["contact"]["window"][0], 5)
        self.assertGreater(result["refined"][5]["kp"][0][0], 100)
        for ball, bounces in [(clip["ball"], [5]), ([None]*11, []),
                              ([[104 + 12*abs(i-5), 10, .9] for i in range(11)], []),
                              ([[100 + 12*(i-5), 55, .9] for i in range(11)], [])]:
            clip.update(ball=ball, bounces=bounces)
            self.assertIsNone(experiment(clip, labels, opts, (3, 8))["contact"])

    def test_only_synchronised_nearby_transients_refine_visual_timing(self):
        from ricardovsky.engines.racket.cues import experiment
        clip, labels = control()
        clip["ball"] = [[104 + 12*abs(i-5), 55, .95] for i in range(11)]
        t = clip["seconds"][5]
        for sync, peaks, expected in [(.003, [t+.005], True), (.1, [t], False), (.003, [t+.15], False),
                                      (.003, [], False)]:
            opts = {"contact": True, "audio": {"sync_error_s": sync, "peaks_s": peaks}}
            event = experiment(clip, labels, opts)["contact"]
            self.assertEqual(event["audio"], expected)
            self.assertAlmostEqual(event["time_s"], t+.005 if expected else t)
        clip["ball"] = []
        self.assertIsNone(experiment(clip, labels, {"contact": True, "audio": {"peaks_s": [t]}})["contact"])

    def test_phase_prior_learns_only_reviewed_training_motion_and_keeps_first_pass(self):
        from ricardovsky.engines.racket.cues import experiment, learn
        clip, labels = control()
        train = {"stroke": "backhand", "view": "side", "start": 0, "end": 10,
                 "phases": [["acceleration", 1, 6], ["follow_through", 6, 9]]}
        with self.assertRaisesRegex(ValueError, "train"):
            learn([("reserved", train, clip, labels)], {"reserved": "test"})
        model = learn([("example", train, clip, labels)], {"example": "train"})
        opts = {"stroke": "backhand", "start": 0, "end": 10, "view": "side"}
        clip["dets"][2][0][1][0][0] += 5
        base = experiment(clip, labels, opts, (3, 8))
        result = experiment(clip, labels, opts, (3, 8), model)
        self.assertEqual(base["joint"], result["joint"])
        self.assertIn(5, result["prior"])
        self.assertNotEqual(result["refined"][5], result["joint"][5])
        self.assertEqual(result["refined"][2], result["joint"][2])
        self.assertAlmostEqual(model[0]["duration_s"], 5/30)
        self.assertAlmostEqual(model[0]["velocity"][1], 5.4)
        self.assertFalse(experiment(clip, labels, dict(opts, stroke="serve"), (3, 8), model)["prior"])

    def test_no_support_or_contact_outside_the_selected_stroke_or_across_a_cut(self):
        from ricardovsky.engines.racket.cues import experiment
        clip, labels = control()
        clip["ball"] = [[104+12*abs(i-5), 55, .95] for i in range(11)]
        opts = {"start": 7, "end": 10, "stroke": "backhand", "support": True, "contact": True}
        result = experiment(clip, labels, opts, (3, 8))
        self.assertIsNone(result["contact"])
        self.assertEqual(result["support"], [])
        clip["cuts"] = [5]
        with self.assertRaisesRegex(ValueError, "boundary"):
            experiment(clip, labels, opts, (3, 8))

    def test_wrong_family_and_atypical_technique_need_two_agreeing_anchors(self):
        from ricardovsky.engines.racket.cues import experiment, learn
        clip, labels = control()
        opts = {"start": 0, "end": 10, "stroke": "serve", "view": "front"}
        example = {**opts, "view": "side", "phases": [["acceleration", 2, 6]]}
        model = learn([("train", example, clip, labels)], {"train": "train"})
        self.assertFalse(experiment(clip, labels, opts, (3, 8), model)["prior"])
        example["phases"] = [["acceleration", 0, 10]]
        model = learn([("train", example, clip, labels)], {"train": "train"})
        self.assertTrue(experiment(clip, labels, opts, (3, 8), model)["prior"])
        for row in clip["dets"]:
            for p in row[0][1]:
                p[0] = 200 - p[0]
        self.assertFalse(experiment(clip, labels, opts, (3, 8), model)["prior"])

    def test_unmarked_vertical_bounce_near_projected_strings_is_not_a_hit(self):
        from ricardovsky.engines.racket.cues import experiment
        clip, labels = control()
        clip["ball"] = [[100 + 5*(i-5), 55 - 12*abs(i-5), .95] for i in range(11)]
        self.assertIsNone(experiment(clip, labels, {"contact": True})["contact"])

    def test_swaps_count_changes_in_nearest_wrist_separately_from_pivot_edits(self):
        from ricardovsky.engines.racket.cues import experiment
        clip, labels = control()
        clip["raw"][4][9] = [100, 105, .95]
        result = experiment(clip, labels, {"stroke": "backhand", "support": True}, (3, 8))
        self.assertEqual(result["swaps"], {"joint": 2, "refined": 2})
        self.assertEqual(result["pivot_changes"], 0)

    def test_held_out_trajectories_across_views_and_families(self):
        from ricardovsky.engines.racket.cues import experiment, learn

        for family, speed in [("backhand", .18), ("serve", .25), ("forehand", -.14)]:
            clip, labels = trajectory(speed, 0)
            example = {"start": 0, "end": 10, "stroke": family, "view": "side",
                       "phases": [["acceleration", 0, 10]]}
            model = learn([("train", example, clip, labels)], {"train": "train"})
            for view, offset in [("side", .03), ("front", .09)]:
                unseen, truth = trajectory(speed, offset, noise=.2)
                opts = {"start": 0, "end": 10, "stroke": family, "view": view}
                result = experiment(unseen, truth, opts, (3, 8), model)
                before, after = [s["shaft_deg"] for s in result["scores"].values()]
                self.assertLess(after, before)
                unseen["dets"][3:8] = [[]]*5
                self.assertEqual(result["refined"], experiment(unseen, {}, opts, (3, 8), model)["refined"])


def trajectory(speed, offset, noise=0):
    import math

    clip, labels = control()
    for i, row in enumerate(clip["dets"]):
        turn = (speed-.18)*(i-5) + offset
        for points in [row[0][1], labels[i][0]["points"]]:
            theta = turn + (noise if i in (2, 8) and points is row[0][1] else 0)
            c, s = math.cos(theta), math.sin(theta)
            for point in points:
                x, y = point[0]-100, point[1]-100
                point[:2] = [100+c*x-s*y, 100+s*x+c*y]
    return clip, labels
