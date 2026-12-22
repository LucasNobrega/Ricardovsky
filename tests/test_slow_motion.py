"""Scale-independent stroke and close-up ball regressions."""
import unittest

import cv2
import numpy as np


class SlowMotionTests(unittest.TestCase):
    def test_colour_candidates_need_a_round_moving_track_in_one_shot(self):
        from ricardovsky.engines.ball.colour import ColourTrack

        tracker = ColourTrack()
        for i in range(16):
            image = np.zeros((288, 512, 3), np.uint8)
            yellow = (35, 230, 185)
            cv2.circle(image, (65, 30), 8, yellow, -1)
            cv2.rectangle(image, (30+i*6, 180), (65+i*6, 190), yellow, -1)
            if i < 10 and i != 4 or i >= 12:
                cv2.circle(image, (150+6*i, 130), 7, yellow, -1)
            tracker.add(i, image, cut=i == 14)
        merged = tracker.merge({3: [(336, 260, .95)]}, (2, 2))
        self.assertEqual(set(merged), set(range(10)) - {4})
        self.assertEqual(merged[3], [(336, 260, .95)])
        self.assertEqual(merged[6][0][:2], (372, 260))

    def test_strokes_ignore_playback_rate_with_repeated_and_interpolated_frames(self):
        from ricardovsky.engines.strokes.rules import RuleStrokeSpotter
        from tests.test_strokes import forehand_swing, pose

        p = forehand_swing()
        for k in (1, 4, 12):
            frames = np.arange(len(p)*k)/k
            a = frames.astype(int)
            smooth = p[a] + (p[np.minimum(a+1, len(p)-1)] - p[a])*(frames-a)[:, None, None]
            for sequence in (smooth, np.repeat(p, k, axis=0)):
                for fps in (5, 25, 120):
                    result = RuleStrokeSpotter().detect(dict(pose(sequence), fps=fps))
                    self.assertEqual([r["type"] for r in result], ["forehand"])
                    self.assertAlmostEqual(result[0]["contact_s"]*fps/k, 50, delta=1)

    def test_racket_can_propose_a_swing_when_the_wrist_barely_moves(self):
        from ricardovsky.engines.strokes.rules import RuleStrokeSpotter
        from tests.test_strokes import body, move, pose

        p = body()
        p[:, 10, 0] = move(610, 655)
        head = [{"kp": [[x, y-20, .9], [x, y+20, .9], [630, 430, .9], [x-15, y, .9], [x+15, y, .9]]}
                for x, y in zip(move(800, 475), move(520, 250))]
        for k in (1, 5):
            doc = pose(np.repeat(p, k, axis=0))
            racket = [r for r in head for _ in range(k)]
            result = RuleStrokeSpotter().detect(doc, objects={"racket": racket})
            self.assertEqual([r["type"] for r in result], ["backhand"])
            self.assertEqual(result[0]["contact_from"], "racket")
        projected = [{**r, "tracked": True} for r in head]
        self.assertFalse(RuleStrokeSpotter().detect(pose(p), objects={"racket": projected}))

    def test_frozen_intro_and_short_drifting_mark_are_not_flights(self):
        from ricardovsky.engines.ball.colour import ColourTrack
        tracker = ColourTrack()
        for i in range(20):
            image = np.zeros((288, 512, 3), np.uint8)
            cv2.circle(image, (100+max(i-10, 0)*5, 80), 7, (0, 255, 200), -1)
            cv2.circle(image, (80+2*i, 200), 8, (0, 255, 200), -1)
            tracker.add(i, image)
        merged = tracker.merge({}, (1, 1))
        self.assertTrue(merged)
        self.assertGreaterEqual(min(merged), 10)
        self.assertTrue(all(y == 80 for row in merged.values() for _, y, _ in row))

    def test_federer_front_forehand(self):
        self.check_clip("federer", 30000/1001, "forehand", 361, [131, 611], 337, 365, 24)

    def test_ferrer_backhand(self):
        self.check_clip("ferrer", 24000/1001, "backhand", 162, [1293, 441], 100, 185, 65)

    def check_clip(self, name, rate, kind, contact, xy, start, end, coverage):
        from pathlib import Path

        from ricardovsky.engines.ball.colour import ColourTrack
        from ricardovsky.engines.strokes.fusion import FusionStrokeSpotter
        from ricardovsky.engines.strokes.rules import RuleStrokeSpotter
        from tests.test_objects import TrackParams, clean, pick
        from tests.test_strokes import pose

        with np.load(Path(__file__).parent / f"fixtures/{name}.npz") as data:
            colour = ColourTrack()
            for i, packed in enumerate(data["masks"]):
                mask = np.unpackbits(packed).reshape(288, 512)
                colour.add(i, mask[..., None] * np.array([35, 230, 185], np.uint8))
            doc = dict(pose(data["joints"]), width=1920, height=1080, viewpoint="front")
            rackets = [None if np.isnan(k).any() else {"kp": k.tolist()} for k in data["heads"]]
        dets = pick(colour.merge({}, (3.75, 3.75)), rate, 1920, TrackParams())
        track, filled, *_ = clean({i: d[:2] for i, d in dets.items()}, len(rackets), rate, 1920)
        self.assertGreaterEqual(sum(p is not None for p in track[start:end]), coverage)
        np.testing.assert_allclose(track[contact], xy, atol=15)
        if name == "federer":
            np.testing.assert_allclose(track[364], [39, 587], atol=15)
        ball = [[*p, None if i in filled else .55] if p else None for i, p in enumerate(track)]
        for fps, repeats in ((6, 1), (rate, 1), (120, 1), (24, 4)):
            repeated = dict(doc, fps=fps, smooth=[f for f in doc["smooth"] for _ in range(repeats)])
            objects = {"racket": [r for r in rackets for _ in range(repeats)],
                       "ball": [b for b in ball for _ in range(repeats)]}
            for model in (RuleStrokeSpotter(), FusionStrokeSpotter()):
                rows = model.detect(repeated, objects=objects)
                self.assertEqual([s["type"] for s in rows], [kind])
                self.assertEqual(rows[0]["contact_from"], "ball")
                self.assertAlmostEqual(rows[0]["contact_s"] * fps / repeats, contact, delta=3)

    def test_two_sweeps_separated_by_a_hold_and_no_swing_on_camera_pan(self):
        from ricardovsky.engines.strokes.rules import RuleStrokeSpotter
        from tests.test_strokes import body, pose

        player = body()
        shift = np.interp(np.arange(100), [0, 20, 30, 60, 70, 99], [0, 0, 300, 300, 0, 0])
        player[:, 10, 0] += shift
        self.assertEqual(len(RuleStrokeSpotter().detect(pose(player))), 2)
        pan = body()
        pan[:, :, 0] += shift[:, None]
        self.assertFalse(RuleStrokeSpotter().detect(pose(pan)))
