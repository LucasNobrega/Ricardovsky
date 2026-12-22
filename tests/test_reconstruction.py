"""Public behaviour of the offline arm and racket experiments. No private footage or GPU."""
import json
import tempfile
import unittest

from ricardovsky.app import App
from ricardovsky.engines.racket.yolo import YoloRacketDetector
from ricardovsky.storage.data_dir import DataDir


class Detector(YoloRacketDetector):
    """Supply raw model output at the GPU boundary."""

    def detect(self, video, weights, **kwargs):
        return json.loads(video.read_text())


def detection(x=100):
    return [[x, 75, 40, 60], [[x, y, .9] for y in (50, 75, 105, 62, 62)]]


class RecordingFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = data = DataDir(tmp.name)
        self.app = App(data)
        self.app.db.migrate()
        self.name = "arm.mp4"
        with self.app.db.session() as s:
            self.vid = s.videos.add(self.name, (30, .1, 200, 200))
            s.videos.set_picks(self.vid, {"near": [[0, 100, 100]], "far": []})
            s.labels.put("racket", self.vid, 0, "done", [], "manual")
        data.models.mkdir()
        data.poses.mkdir()
        self.detector = Detector()
        self.detector.weights(data.models).write_bytes(b"weights")
        data.video_path(self.name).write_text(json.dumps([[detection()], [], [detection(110)]]))
        joints = [None] * 17
        joints[6], joints[8], joints[10] = [40, 130], [100, 130], [100, 100]
        raw = [point + [.8] if point else None for point in joints]
        pose = {"frames": 3, "fps": 30, "video": self.name, "params": {"stride": 2}, "id_switches": [2],
                "smooth": [joints] * 3, "raw": [raw, [None] * 17, raw]}
        data.pose_path(self.name).write_text(json.dumps(pose))


class CacheTests(RecordingFixture):
    def test_replay_keeps_player_id_for_each_segment_when_available(self):
        from ricardovsky.worker.reconstruction import prepare

        path = self.data.pose_path(self.name)
        pose = json.loads(path.read_text())
        pose["people"] = [[0, 1, 0], [2, 2, 1]]
        path.write_text(json.dumps(pose))
        prepare(self.app, self.name, detector=self.detector)
        replay = prepare(self.app, self.name, detector=self.detector)
        self.assertEqual(replay.observations["people"], pose["people"])

    def test_export_preserves_source_frames_and_separates_labels(self):
        from ricardovsky.worker.reconstruction import prepare

        sample = prepare(self.app, self.name, detector=self.detector)
        clip = sample.observations
        self.assertEqual(clip["frames"], [0, 1, 2])
        self.assertEqual(clip["seconds"], [0, 1 / 30, 2 / 30])
        self.assertEqual(clip["raw"][2][10], [100, 100, .8])
        self.assertIsNone(clip["raw"][1][10])
        self.assertEqual(clip["id_switches"], [2])
        self.assertEqual(clip["dets"], [[detection()], [], [detection(110)]])
        self.assertNotIn("labels", clip)
        self.assertEqual(sample.labels, {0: []})
        self.assertEqual(sample.manifest["picks"]["near"], [[0, 100, 100]])
        self.assertEqual(sample.manifest["stride"], 2)

    def test_reuse_then_invalidate_when_detection_or_scoring_inputs_change(self):
        from ricardovsky.worker.reconstruction import prepare

        def read():
            return prepare(self.app, self.name, detector=self.detector)

        first = read()
        self.assertFalse(first.reused)
        second = read()
        self.assertTrue(second.reused)
        self.assertEqual(first.observations, second.observations)
        keys = [first.key]
        for field in ("video", "labels", "checkpoint", "pose"):
            self.assertEqual(len(first.manifest["hashes"][field]), 64)
        self.assertTrue(first.manifest["revision"])
        self.detector = Detector(Detector.Params(conf=.52))
        keys.append(read().key)
        self.detector.weights(self.data.models).write_bytes(b"new weights")
        keys.append(read().key)
        with self.app.db.session() as session:
            session.labels.put("racket", self.vid, 1, "done", [], "manual")
        keys.append(read().key)
        self.data.video_path(self.name).write_text(json.dumps([[], [], []]))
        updated = read()
        keys.append(updated.key)
        self.assertEqual(updated.observations["dets"], [[], [], []])
        self.assertEqual(len(set(keys)), 5)

    def test_reserved_inputs_rejected_before_opening_the_recording(self):
        from ricardovsky.worker.reconstruction import prepare

        with self.assertRaisesRegex(ValueError, "reserved.mp4.*test"):
            prepare(self.app, "reserved.mp4", detector=self.detector)
        self.assertFalse((self.data.root / "eval").exists())

    def test_reject_labels_outside_cached_video(self):
        from ricardovsky.worker.reconstruction import prepare

        with self.app.db.session() as session:
            session.labels.put("racket", self.vid, 3, "done", [], "manual")
        with self.assertRaisesRegex(ValueError, "label.*frame"):
            prepare(self.app, self.name, detector=self.detector)

    def test_truncated_decode_does_not_create_a_misaligned_cache(self):
        from ricardovsky.worker.reconstruction import prepare

        self.data.video_path(self.name).write_text("[[]]")
        with self.assertRaisesRegex(ValueError, "frame"):
            prepare(self.app, self.name, detector=self.detector)
        self.assertFalse(list(self.data.root.rglob("observations.json")))


class TrialTests(unittest.TestCase):
    def test_windows_use_source_frames_and_stop_at_cuts_and_switches(self):
        from ricardovsky.engines.racket.benchmark import windows

        clip = {"frames": list(range(33)), "cuts": [0, 6], "id_switches": [17]}
        trials = list(windows(clip))
        self.assertEqual({b - a for a, b in trials}, {3, 5, 10, 15})
        self.assertIn((0, 3), trials)
        self.assertIn((3, 6), trials)
        self.assertIn((18, 33), trials)
        self.assertEqual(len(trials), len(set(trials)))
        self.assertFalse(any(a < boundary < b for a, b in trials for boundary in [6, 17]))

    def test_hidden_candidates_cannot_affect_any_method(self):
        from ricardovsky.engines.racket.benchmark import predict

        clip = swing(10)
        before = predict(clip, (3, 6))
        self.assertEqual(set(before), {"raw", "none", "interp", "held"})
        self.assertEqual(before["raw"][3:6], [None] * 3)
        self.assertEqual(before["raw"][2]["kp"], detection()[1])
        self.assertEqual(before["raw"][6]["kp"], detection()[1])
        self.assertEqual(before["none"][2]["kp"][2][:2], [100, 100])
        self.assertEqual(before["raw"][2]["kp"][2][:2], [100, 105])
        for method in ("interp", "held"):
            self.assertTrue(all(r["tracked"] for r in before[method][3:6]))
        self.assertEqual(clip["dets"][3], [detection()])
        clip["dets"][3:6] = [[detection(105), detection(115)]] * 3
        self.assertEqual(before, predict(clip, (3, 6)))
        self.assertIsNotNone(predict(clip)["raw"][3])


def swing(n):
    j = [None] * 17
    j[6], j[8], j[10] = [40, 130], [100, 130], [100, 100]
    return {"frames": list(range(n)), "cuts": [0], "id_switches": [], "fps": 30, "hand": "right",
            "smooth": [j] * n, "dets": [[detection()] for _ in range(n)]}


class ScoringTests(unittest.TestCase):
    def test_paired_metrics_count_misses_and_exclude_hidden_points(self):
        from ricardovsky.engines.racket.benchmark import score

        clip = swing(5)
        label = {"box": [50, 0, 150, 100], "points": [
            [100, 55, 2], [100, 75, 2], [100, 110, 1], None, [145, 55, 2]]}
        # A far-away handle must not win even when its head matches a prediction.
        other = {"box": label["box"], "points": [None, None, [10, 10, 2], None, None]}
        labels = {0: [other, label], 1: [label], 2: [], 3: []}
        hit = {"kp": detection()[1]}
        result = score(clip, labels, [hit, None, None, hit, hit], range(5))
        self.assertEqual((result["targets"], result["found"], result["coverage"]), (2, 1, .5))
        self.assertEqual((result["empty"], result["false_positives"]), (2, 1))
        self.assertEqual((result["visible"], result["hidden"], result["missing"]), (6, 2, 2))
        self.assertAlmostEqual(result["pck"], 2 / 6)
        self.assertEqual(result["tip_px"], 5)
        self.assertEqual(result["centre_px"], 2.5)
        self.assertEqual(result["shaft_deg"], 0)
        self.assertEqual(result["target_indices"], {0: 1, 1: 0})

    def test_benchmark_separates_gap_types_and_replays_one_mask(self):
        from ricardovsky.engines.racket.benchmark import run

        clip = swing(12)
        clip["dets"][4] = []
        clip["cuts"] = [0, 9]
        obj = {"box": [50, 20, 150, 120], "points": [[x, y, 2] for x, y, _ in detection()[1]]}
        labels = {f: [obj] for f in range(12)}
        report = run(clip, labels, lengths=(3,))
        self.assertEqual(report["summary"]["natural"]["held"]["targets"], 1)
        self.assertEqual(report["summary"]["unmasked"]["raw"]["found"], 11)
        self.assertEqual(report["summary"]["3"]["raw"]["targets"], 24)
        self.assertEqual(report["summary"]["3"]["raw"]["pck"], 0)
        self.assertGreater(report["summary"]["3"]["held"]["runtime_ms"], 0)
        trials = report["trials"]
        self.assertEqual(len(trials), 8)
        self.assertEqual({t["kind"] for t in trials}, {"leading", "trailing", "bracketed", "unsupported"})
        self.assertTrue(all(t["end"] <= 9 or t["start"] >= 9 for t in trials))
        replay = run(clip, labels, trial_id=trials[2]["id"])
        self.assertEqual(replay["trials"], trials[2:3])
        self.assertEqual(replay["summary"]["3"]["held"]["targets"], 3)
        with self.assertRaises(ValueError):
            run(clip, labels, trial_id="bogus")


class ReportTests(RecordingFixture):
    def test_cue_report_checks_training_groups_and_keeps_evaluation_separate(self):
        from ricardovsky.worker.reconstruction import cue_report

        opts = {"stroke": "backhand", "start": 0, "end": 1, "support": True, "contact": True}
        args = {"detector": self.detector, "hand": "right"}
        path = cue_report(self.app, self.name, opts, **args)
        report = json.loads(path.read_text())
        self.assertEqual(report["scores"]["joint"], report["scores"]["refined"])
        self.assertIsNone(report["contact"])
        self.assertIsNone(report["false_contact"])
        with self.assertRaisesRegex(ValueError, "frozen"):
            cue_report(self.app, self.name, {**opts, "training": {"reserved.mp4": []}}, **args)

    def test_offline_comparison_preserves_baseline_and_produces_inspectable_replay(self):
        from ricardovsky.worker.reconstruction import benchmark

        args = {"hand": "right", "detector": self.detector}
        baseline = benchmark(self.app, self.name, **args)
        report = (baseline / "report.json").read_bytes()
        folder = benchmark(self.app, self.name, compare=True, **args)
        self.assertEqual((baseline / "report.json").read_bytes(), report)
        self.assertEqual(folder, baseline / "comparison")
        self.assertIn("rigid", json.loads((folder / "report.json").read_text())["replay"])
        self.assertIn("Paired", (folder / "report.md").read_text())
        html = (folder / "report.html").read_text()
        for status in ("observed", "corrected", "filled", "projected", "unavailable"):
            self.assertIn(status, html)

    def test_comparison_keeps_scoring_only_evidence_out_of_observations(self):
        from ricardovsky.worker.reconstruction import benchmark

        with self.app.db.session() as db:
            sid = db.strokes.add_manual_set(self.vid, "review")
            db.strokes.add(sid, {"start_s": 0, "end_s": .1, "type": "forehand", "contact_s": .04})
        path = self.data.pose_path(self.name)
        pose = json.loads(path.read_text())
        pose["people"] = [[0, 1, 0], [2, 2, 1]]
        path.write_text(json.dumps(pose))
        identities = self.data.root / "reviewed.json"
        identities.write_text('{"0": 0, "2": 0}')
        folder = benchmark(self.app, self.name, hand="right", detector=self.detector, compare=True,
                           identity_file=identities)
        report = json.loads((folder / "report.json").read_text())
        self.assertEqual(report["wrong_player_frames"], 1)
        self.assertEqual(report["labelled_contacts"], 1)
        self.assertNotIn("contact_s", (folder.parent / "observations.json").read_text())

    def test_save_baseline_report(self):
        from ricardovsky.worker.reconstruction import benchmark

        folder = benchmark(self.app, self.name, hand="right", detector=self.detector)
        report = json.loads((folder / "report.json").read_text())
        self.assertEqual(report["cache_key"], folder.name)
        self.assertEqual(report["hand"], "right")
        self.assertIn("PCK@0.1", (folder / "report.md").read_text())
        self.assertEqual(report["summary"]["unmasked"]["raw"]["false_positives"], 1)
        self.assertEqual(report["summary"]["unmasked"]["held"]["targets"], 0)

    def test_replay_keeps_full_report_and_records_the_same_trial(self):
        from ricardovsky.worker.reconstruction import benchmark

        path = self.data.pose_path(self.name)
        pose = json.loads(path.read_text())
        pose["id_switches"] = []
        path.write_text(json.dumps(pose))
        folder = benchmark(self.app, self.name, hand="right", detector=self.detector)
        full = (folder / "report.json").read_text()
        benchmark(self.app, self.name, hand="right", detector=self.detector, trial_id="0-3")
        self.assertEqual((folder / "report.json").read_text(), full)
        replay = json.loads((folder / "trial-0-3.json").read_text())
        self.assertEqual(replay["trials"], json.loads(full)["trials"])

    def test_no_hand_voting_from_hidden_observations(self):
        from ricardovsky.worker.reconstruction import benchmark

        with self.assertRaisesRegex(ValueError, "hand"):
            benchmark(self.app, self.name, detector=self.detector)

    def test_cli_refuses_reserved_clip_without_loading_weights(self):
        import os
        import subprocess
        import sys

        env = dict(os.environ, RICARDOVSKY_PATHS_DATA=str(self.data.root),
                   RICARDOVSKY_CONFIG=str(self.data.root / "none.toml"))
        result = subprocess.run([sys.executable, "-m", "ricardovsky.worker", "benchmark-racket",
                                 "reserved.mp4", "--cache-only"], check=False, capture_output=True, text=True, env=env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("reserved.mp4 is test", result.stderr)


class ArmObservationTests(unittest.TestCase):
    def test_visible_butt_survives_missing_tip(self):
        import numpy as np

        from ricardovsky.engines.racket.arm import ArmState

        pose = np.zeros((1, 17, 2))
        racket = np.full((1, 5, 2), np.nan)
        racket[0, 2] = [3, 7]
        state = ArmState.observe(pose, racket, "right")
        self.assertTrue(np.isnan(state.angles[0, 2]))
        np.testing.assert_array_equal(state.measured_butt, [[3, 7]])

    def test_player_switch_applies_to_all_joints(self):
        import numpy as np

        from ricardovsky.engines.racket.arm import angular_motion

        angles = [[0, 0, 0], [0, 0, 0], [2, 2, 2], [2, 2, 2]]
        _, velocity, acceleration = angular_motion(angles, [0, .1, .3, .4], iter([2]))
        np.testing.assert_allclose(velocity, 0)
        self.assertTrue(np.isnan(acceleration).all())


class ArmReplayTests(RecordingFixture):
    def test_trace_uses_physical_butt_and_resets_at_switch(self):
        from ricardovsky.worker.reconstruction import benchmark

        folder = benchmark(self.app, self.name, hand="right", detector=self.detector)
        trace = json.loads((folder / "arm.json").read_text())
        self.assertEqual(trace["frames"], [0, 1, 2])
        self.assertEqual(trace["seconds"], [0, 1 / 30, 2 / 30])
        self.assertEqual(trace["butt_px"], [[100, 105], None, [110, 105]])
        self.assertEqual(trace["lengths_px"][0], [60, 30, 50])
        self.assertEqual(trace["velocity_rad_s"][0], [0, 0, None])
        self.assertEqual(trace["velocity_rad_s"][2], [None] * 3)
        self.assertIsNone(trace["angles_rad"][1][2])


class TargetTests(unittest.TestCase):
    def test_multiple_rackets_without_pose_are_ambiguous(self):
        from ricardovsky.engines.racket.benchmark import score

        clip = swing(1)
        clip["smooth"][0] = None
        result = score(clip, {0: [{}, {}]}, [None], [0])
        self.assertEqual(result["ambiguous"], 1)
        self.assertEqual(result["targets"], 0)


if __name__ == "__main__":
    unittest.main()
