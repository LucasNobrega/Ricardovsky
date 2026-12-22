"""Synthetic vision experiments. No weights or videos required."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ricardovsky import config
from ricardovsky.app import App
from ricardovsky.domain.geometry import METRES, Camera, CourtCameras, follow
from ricardovsky.engines.ball.ekf import CourtMotion, observation
from ricardovsky.engines.ball.kalman import KalmanParams, KalmanPicker
from ricardovsky.engines.ball.track import (
    BallisticFlightTracker,
    BallTrack,
    CourtEventClassifier,
    NearestPicker,
)
from ricardovsky.engines.pose.smooth import AdaptiveSmoother, SavitzkyGolaySmoother
from ricardovsky.engines.racket.arm import ArmState, angular_motion
from ricardovsky.engines.racket.guided import GuidedParams, GuidedRacketDetector, region
from ricardovsky.engines.racket.yolo import WristSelector
from ricardovsky.storage.data_dir import DataDir


class ConfigurationTests(unittest.TestCase):
    def test_worker_records_algorithms_and_marks_fills(self):
        settings = config.Settings.read(Path(__file__).parents[1] / "ricardovsky.example.toml", {
            "RICARDOVSKY_WORKER_MOTION_CORRECTIONS": "true",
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


class CourtFilterTests(unittest.TestCase):
    width, height, fps = 1280, 720, 30

    @staticmethod
    def camera(offset=0.):
        # Known pinhole, looking along the court from 8 m above the near end.
        centre = np.array([offset, -28., 8.])
        forward = np.array([0., 28., -8.])
        forward /= np.linalg.norm(forward)
        right = np.array([1., 0., 0.])
        rotation = np.stack([right, np.cross(forward, right), forward])
        k = np.array([[1400., 0., 640.], [0., 1400., 360.], [0., 0., 1.]])
        return Camera(k @ np.column_stack([rotation, -rotation @ centre]))

    @classmethod
    def lines(cls, offset=0.):
        return cls.camera(offset).project(np.c_[METRES, np.zeros(len(METRES))])

    def ball(self, f, offset=0.):
        t = f / self.fps
        xyz = [5*t, 0., 1.5 + 3.4*t - 4.905*t*t]
        return (*self.camera(offset).project([xyz])[0], .9)

    def test_jacobian_and_prediction(self):
        camera = self.camera()
        xyz = np.array([1., -8., 2.])
        pixel, h = observation(camera, xyz)
        for j, step in enumerate(np.eye(3) * 1e-6):
            moved, _ = observation(camera, xyz + step)
            np.testing.assert_allclose((moved - pixel) / 1e-6, h[:, j], atol=1e-5)
        np.testing.assert_equal(h[:, 3:], 0.)
        self.assertIsNone(observation(camera, [0., -40., 0.]))
        motion = CourtMotion.start(0, self.ball(0), self.width, KalmanParams(), camera)
        np.testing.assert_allclose(observation(camera, motion.state[:3])[0], self.ball(0)[:2])
        self.assertGreater(motion.cov[1, 1], motion.cov[0, 0] * 100)
        motion.state[:] = [0., -10., 1., 3., 20., 5.]
        state, _ = motion.predict(.5)
        np.testing.assert_allclose(state, [1.5, 0., 2.27375, 3., 20., .095], atol=1e-9)

    def test_depth_motion_and_rejected_measurement(self):
        camera = self.camera()

        def candidate(f):
            t = f / self.fps
            return (*camera.project([[2*t, -16*t, 1.5 + 3.5*t - 4.905*t*t]])[0], .9)

        motion = CourtMotion.start(0, candidate(0), self.width, KalmanParams(), camera)
        for f in range(1, 24):
            self.assertEqual(motion.update(f, [candidate(f)], self.fps, camera), candidate(f))
        self.assertLess(motion.state[1], -8.)
        self.assertGreater(motion.state[2], 0.)
        np.testing.assert_allclose(motion.cov, motion.cov.T, atol=1e-9)
        self.assertGreater(np.linalg.eigvalsh(motion.cov).min(), 0.)
        before = motion.state.copy()
        x, y, _ = candidate(24)
        self.assertIsNone(motion.update(24, [(x - 90, y, .99)], self.fps, camera))
        self.assertEqual(motion.frame, 23)
        np.testing.assert_equal(motion.state, before)

    def test_camera_move_during_occlusion(self):
        shots = [(0, 21, self.lines()), (21, 29, self.lines(1.4))]
        cameras = CourtCameras(follow(shots), self.width, self.height)
        # Hidden just as the camera starts moving. A distractor continues the old pixel path.
        cands = {f: [self.ball(f)] for f in range(11)}
        actual = self.ball(16, 1.4 * 6 / 14.5)
        cands[16] = [self.ball(16), actual]
        flat = KalmanPicker(KalmanParams(use_court=False)).pick(cands, self.fps, self.width, camera=cameras)
        self.assertEqual(flat[16], self.ball(16))
        self.assertEqual(cameras.available, 0)
        picks = KalmanPicker().pick(cands, self.fps, self.width, camera=cameras)
        self.assertEqual(set(picks), set(cands))
        self.assertEqual(picks[16], actual)
        self.assertEqual(cameras.available, len(cands))
        self.assertEqual(KalmanPicker().pick(cands, self.fps, self.width, cuts=[12], camera=cameras)[16],
                         self.ball(16))

    def test_worker_calibration_and_fallback(self):
        objects = App(DataDir(".")).steps()["objects"]
        objects.motion = True
        objects.ball["picker"] = KalmanPicker()
        cands = {f: [self.ball(f)] for f in range(22)}
        with patch.object(objects.ball["detector"], "weights", return_value=None), patch.object(
                objects.ball["detector"], "detect", return_value=(cands, 22, self.fps, (self.width, self.height))):
            for lines, calibrated in [(self.lines(), True), ([[1., 2.]] * len(METRES), False),
                                      ((METRES * [30., -15.] + [640., 360.]).tolist(), False), (None, False)]:
                result = objects.ball_track("fixture", [(0, 22, lines)], [], None)
                counts = objects.document("fixture", result, None, None)["params"]["ball_camera_frames"]
                self.assertGreater(counts["calibrated" if calibrated else "unavailable"], 0)
                self.assertEqual(counts["unavailable" if calibrated else "calibrated"], 0)
                self.assertEqual(result["dets"][12], self.ball(12))

    def test_invalid_acceleration(self):
        for value in [0., np.inf, np.nan]:
            with self.assertRaises(ValueError):
                KalmanParams(acceleration_mps2=value)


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


class ArmKinematicsTests(unittest.TestCase):
    def test_both_arms_round_trip_and_retain_physical_butt(self):
        for hand, shoulder, sign in (("right", 6, 1), ("left", 5, -1)):
            pose = np.full((1, 17, 2), np.nan)
            points = np.array([[0, 0], [60, 0], [60, 40]]) * [sign, 1] + 200
            pose[0, shoulder:shoulder + 5:2] = points
            racket = points[-1] + np.array([[[80, 0], [40, 0], [-5, 0], [60, -12], [60, 12]]]) * [sign, 1]
            state = ArmState.observe(pose, racket, hand)
            np.testing.assert_allclose(state.lengths, [[60, 40, 80]])
            np.testing.assert_allclose(state.angles[0, 1:], sign * np.array([np.pi / 2, -np.pi / 2]))
            arm, projected = state.forward()
            np.testing.assert_allclose(arm[0], points)
            np.testing.assert_allclose(projected, racket)
            self.assertAlmostEqual(np.linalg.norm(arm[0, 2] - projected[0, 2]), 5)

    def test_turn_changes_the_tip_around_a_fixed_wrist(self):
        state = ArmState(np.array([[10, 10]]), np.array([[30, 20, 50]]), np.array([[0, 0, np.pi / 2]]),
                         np.array([[[1, 0], [.5, 0], [0, 0], [.75, -.2], [.75, .2]]]))
        arm, racket = state.forward()
        np.testing.assert_allclose(arm[0, 2], [60, 10])
        np.testing.assert_allclose(racket[0, 0], [60, 60])
        np.testing.assert_allclose(racket[0, 2], arm[0, 2])

    def test_missing_and_foreshortened_links(self):
        pose = np.zeros((3, 17, 2))
        pose[:, 8] = [30, 0]
        pose[:, 10] = [30, 40]
        pose[0, 10] = [30, .1]
        pose[1, 8] = np.nan
        state = ArmState.observe(pose, np.full((3, 5, 2), np.nan), "right")
        self.assertTrue(np.isnan(state.angles[:2, 1:]).all())
        self.assertTrue(np.isnan(state.angles[1]).all())
        arm, racket = state.forward()
        self.assertTrue(np.isnan(racket).all())
        np.testing.assert_allclose(arm[2, 2], [30, 40])

    def test_unwrap_and_differentiate_in_video_time(self):
        t = np.array([0, .15, .25, .5, .6, .7, .9])
        angle = 3 + 2 * t + t**2
        values = np.column_stack(((angle + np.pi) % (2 * np.pi) - np.pi, t))
        values[4:, 0] = [-2, -2, -2]
        values[2, 1] = np.nan
        unwrapped, speed, acceleration = angular_motion(values, t, cuts=[4])
        np.testing.assert_allclose(unwrapped[:4, 0], angle[:4])
        np.testing.assert_allclose(speed[:4, 0], 2 + 2 * t[:4])
        np.testing.assert_allclose(acceleration[:4, 0], 2)
        np.testing.assert_allclose(speed[4:, 0], 0, atol=1e-10)
        self.assertTrue(np.isnan(speed[2:4, 1]).all())
        self.assertTrue(np.isnan(acceleration[:4, 1]).all())
        with self.assertRaises(ValueError):
            angular_motion(values, t * 0)


if __name__ == "__main__":
    unittest.main()
