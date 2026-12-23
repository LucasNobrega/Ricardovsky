"""Synthetic checks for TLD-0037. No worker, model training, media or GPU."""
import io
import json
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from copy import deepcopy
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from ricardovsky.app import App
from ricardovsky.domain.splits import PARTITIONS, partition, ranges, reviewed_labels
from ricardovsky.engines.racket.train import (
    FailureCounts,
    RacketExport,
    RacketTrainer,
    better,
)
from ricardovsky.engines.racket.yolo import YoloRacketDetector
from ricardovsky.engines.strokes.evaluate import StrokeEvaluator
from ricardovsky.engines.strokes.train import reviewed_examples
from ricardovsky.storage.data_dir import DataDir
from ricardovsky.worker import cli, experiments, splits


def shot(t):
    return {"start_s": t - 0.1, "end_s": t + 0.1, "contact_s": t, "type": "serve"}


def recording(name):
    return {"players": [name], "source": name, "session": name, "duration_s": 8, "reviewed": [[0, 3], [5, 7]]}


class Coverage(unittest.TestCase):
    def setUp(self):
        self.clip = {**recording("a"), "name": "a", "fps": 25, "labels": [shot(1), shot(4), dict(shot(2), contact_s=None)],
                     "pred": [shot(1), shot(2), shot(4)]}

    def test_failure_counts(self):
        result = Mock(orig_shape=(100, 100))
        result.boxes.xywh.cpu().numpy.return_value = np.array([[50, 50, 40, 40], [50, 50, 38, 40]])
        result.boxes.conf.cpu().numpy.return_value = np.array([.9, .4])
        result.keypoints.xy.cpu().numpy.return_value = np.full((2, 5, 2), 50)
        gt = np.array([.5, .5, .4, .4] + [.5, .5, 2] * 3 + [.3, .3, 1] + [0, 0, 0])
        counts = FailureCounts(.1)
        counts.add(result, [gt])
        counts.add(result, [])
        self.assertEqual(counts.rows["small"], [1, 1])
        self.assertEqual(counts.rows["visible"], [3, 3])
        self.assertEqual(counts.rows["hidden"], [0, 1])
        self.assertEqual(counts.rows["low"], [0, 2])
        self.assertEqual(counts.rows["high"], [1, 2])

    def test_mixed(self):
        original = deepcopy(self.clip)
        score = StrokeEvaluator([self.clip])
        self.assertEqual(score.diagnostics()["all_confusion"]["serve"]["serve"], 2)
        self.assertEqual(score.overall()["joint_f1"], 1)
        self.assertEqual(score.overall()["timed_confusion"]["serve"]["serve"], 1)
        self.assertEqual(score.ignored, 1)
        self.assertEqual(len(score.pairs), 1)
        self.assertEqual(len(score.live_pairs), 1)
        self.assertIn("1 predictions outside", score.report())
        self.assertEqual(self.clip, original)

    def test_holdout_report_by_recording(self):
        with patch.object(experiments, "inputs", return_value=({}, None, {})), \
                patch.object(experiments, "prediction", return_value=self.clip):
            _, scores = experiments.report(None, {"a": {"shots": []}}, {"a": {}}, {"fusion": Mock()}, None)
        video = scores["fusion"]["videos"]["a"]
        self.assertEqual(video["matches"], 2)
        self.assertEqual(video["outside"], 1)
        self.assertEqual(video["all_confusion"]["serve"]["serve"], 2)
        self.assertEqual(video["timed_confusion"]["serve"]["serve"], 1)

    def test_ambiguous_prediction(self):
        clip = {**self.clip, "labels": [shot(1), dict(shot(1), contact_s=None)], "pred": [shot(1)]}
        score = StrokeEvaluator([clip])
        self.assertEqual(score.overall()["recall"], 0.5)
        self.assertFalse(score.live_pairs)
        self.assertEqual(len(score.pairs), 1)

    def test_duplicates_and_negatives(self):
        self.clip["pred"] += [shot(2), shot(5), shot(7)]
        metrics = StrokeEvaluator([self.clip]).overall()
        self.assertEqual(metrics["predictions"], 4)
        self.assertEqual(metrics["outside"], 2)
        self.assertEqual(metrics["precision"], 0.5)

    def test_no_matching_across_gap(self):
        clip = {**self.clip, "reviewed": [[0, 1.1], [1.11, 2]], "labels": [shot(1)], "pred": [shot(1.12)]}
        self.assertEqual(StrokeEvaluator([clip]).overall()["matches"], 0)

    def test_invalid_ranges(self):
        for spans in ([[1, 2], [1.5, 4]], [[-1, 2]], [[1, 10]], [[1, 1]], [[0, float("nan")]]):
            with self.assertRaises(ValueError):
                ranges(spans, 8)
        with self.assertRaisesRegex(ValueError, "cuts through"):
            reviewed_labels([shot(1)], [[0, 1]])
        self.assertEqual(ranges([[0, 1], [1, 3]], 8), [[0, 3]])

    def test_frame_training_excludes_gaps_and_includes_negatives(self):
        examples = reviewed_examples({"smooth": [None] * 200, "fps": 25}, "right", [], [[0, 3], [5, 7]])
        self.assertEqual([len(y) for _, y in examples], [75, 50])
        self.assertTrue(all((y == 0).all() for _, y in examples))


class Groups(unittest.TestCase):
    def setUp(self):
        self.rows = {k: recording(k) for k in "abcdefg"}
        self.rows["a"]["players"].append("B")
        self.rows["b"]["source"] = "c"
        self.rows["c"]["session"] = "d"
        self.rows["d"]["player_id"] = self.rows["e"]["player_id"] = 4

    def test_transitive_and_deterministic(self):
        result = partition(self.rows)
        self.assertEqual(result, partition(dict(reversed(list(self.rows.items())))))
        self.assertEqual(len({result[n]["split"] for n in "abcde"}), 1)
        self.assertEqual({r["split"] for r in result.values()}, set(PARTITIONS))

    def test_conflict_and_too_few(self):
        self.rows["a"]["split"] = "train"
        self.rows["e"]["split"] = "validation"
        with self.assertRaisesRegex(ValueError, "conflicting"):
            partition(self.rows)
        with self.assertRaisesRegex(ValueError, "independent"):
            partition({"a": recording("a")})


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data = self.data = DataDir(tmp.name)
        self.ctx = App(data)
        self.ctx.db = Mock()
        s = self.session = Mock()
        self.ctx.db.session.return_value = nullcontext(s)
        s.videos.recordings.return_value = {n: {"duration_s": 8, "player_id": None} for n in "abc"}
        s.strokes.labelled.side_effect = lambda names: [{"filename": n, "fps": 25, "hand": None, "labels": [shot(1)]} for n in sorted(names)]
        s.videos.cameras.return_value = {}
        s.court.shots_of.return_value = []
        self.enterContext(patch.multiple(cli, CTX=self.ctx, DATA=data))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        (data.root / "splits").mkdir()
        (data.root / "splits" / "reviewed.json").write_text(json.dumps({"a": {"duration_s": 8, "reviewed": [[0, 3]]}}))
        cli.split_dataset(["--init"])
        draft = data.root / "splits" / "recordings.json"
        self.assertEqual(json.loads(draft.read_text())["a"]["reviewed"], [[0, 3]])
        self.rows = {n: {**recording(n), "split": role} for n, role in zip("abc", PARTITIONS)}
        draft.write_text(json.dumps(self.rows))
        cli.split_dataset(["--freeze"])
        s.strokes.labelled.reset_mock()

    def test_freeze_once_reject_edit(self):
        with self.assertRaises(SystemExit):
            cli.split_dataset(["--freeze"])
        path = self.data.root / "splits" / "frozen.json"
        path.write_text(path.read_text().replace('"train"', '"test"'))
        with self.assertRaisesRegex(ValueError, "checksum"):
            splits.load(self.data)

    def test_training_never_reads_final(self):
        self.data.poses.mkdir()
        for n in "ab":
            self.data.pose_path(n).write_text(json.dumps({"smooth": [None] * 200, "fps": 25}))
        with patch.object(experiments.training, "train") as fit, patch.object(experiments.training, "frame_scores", return_value={}), \
                patch.object(experiments.training, "save", lambda net, path, width, rec: path.write_bytes(b"fixture")), \
                patch.object(experiments, "report", return_value=("text", {})):
            with self.assertRaises(SystemExit):
                cli.train_strokes(["--test", "c"])
            fit.assert_not_called()
            cli.train_strokes([])
            self.session.strokes.labelled.assert_called_once_with({"a", "b"})
            self.assertEqual(len(fit.call_args.args[0]), 2)
        runs = list(experiments.registry(self.data).records())
        record = next(r for r in runs if r["status"] == "completed")
        self.assertEqual(record["videos"], {"train": ["a"], "validation": ["b"]})
        self.assertNotIn("c", record["sources"])

    def test_evaluation_selection(self):
        for args, name in [([], "b"), (["--final"], "c")]:
            with self.assertRaises(SystemExit):  # absent pose files must fail closed
                cli.eval_strokes(["--spotter", "rules", *args])
            self.session.strokes.labelled.assert_called_with({name})
        self.session.videos.recordings.return_value["a"]["player_id"] = 123
        with self.assertRaisesRegex(ValueError, "changed"):
            splits.select(self.session, splits.load(self.data), {"test"})

    def test_validation_only_then_explicit_racket_test(self):
        self.session.jobs.running.return_value = False
        root = self.data.root / "datasets"
        public = root / "racket-yolo"
        public.mkdir(parents=True)
        (public / "data.yaml").touch()
        own = root / "racket-own"
        (own / "images" / "val").mkdir(parents=True)
        (own / "manifest.json").write_text(json.dumps({"split_hash": splits.load(self.data)["hash"]}))
        candidate = root / "fixture.pt"
        import torch
        torch.save({"train_args": {"model": "yolo26s-pose.pt", "imgsz": 960, "batch": 16},
                    "train_results": {"epoch": [1, 2, 3], "time": [3600.0, 7200.0, 9000.0]}}, candidate)
        self.data.models.mkdir()
        with patch.object(RacketTrainer, "train", return_value=candidate), patch.object(RacketTrainer, "pck", return_value=(0.8, {}, 1, 120)) as score:
            cli.train_racket([])
            self.assertEqual([call.kwargs["split"] for call in score.call_args_list], ["val", "val"])
            record = json.loads((self.data.models / YoloRacketDetector.FILE).with_suffix(".json").read_text())
            self.assertEqual(record["training"], {"base": "yolo26s-pose.pt", "imgsz": 960, "batch": 16, "epochs": 3, "hours": 2.5})
            cli.final_racket([])
            score.assert_called_with(self.data.models / YoloRacketDetector.FILE, split="test", root=own, diagnostics={})

    def test_stale_stroke_weights(self):
        model = self.data.root / "net.pt"
        model.write_bytes(b"fixture")
        meta = {"split_hash": "old", "sha256": splits.digest(model.read_bytes())}
        model.with_suffix(".json").write_text(json.dumps(meta))
        spotter = Mock()
        spotter.params.weights = model
        with self.assertRaisesRegex(ValueError, "verified stroke model"):
            splits.check_weights(self.data, spotter, splits.load(self.data))

    def test_kaggle_receipt(self):
        path = self.data.root / "best.pt"
        path.write_bytes(b"weights")
        meta = {"split_hash": "split", "development": "v1"}
        (self.data.root / "development.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "missing Kaggle receipt"):
            splits.check_import(path, self.data.root, "split")
        path.with_suffix(".json").write_text(json.dumps({**meta, "sha256": splits.digest(path.read_bytes())}))
        splits.check_import(path, self.data.root, "split")
        path.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "do not match"):
            splits.check_import(path, self.data.root, "split")

    def test_racket_groups_and_stale_export(self):
        assignment, sha = splits.racket_partition(self.ctx)
        exporter = RacketExport(None, assignment=assignment, split_hash=sha)
        self.assertEqual([exporter.split(n) for n in "abc"], ["train", "val", "test"])
        with self.assertRaisesRegex(ValueError, "export"):
            splits.check_racket_export(self.ctx, self.data.root)
        self.assertFalse(better({"racketvision": {"rackets": 0}}, None, 1)[0])


class Footage(unittest.TestCase):
    """TLD-0046: footage kept apart, not players, and a library that goes on changing after the freeze."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = DataDir(tmp.name)
        self.ctx = App(self.data)
        self.ctx.db = Mock()
        s = self.session = Mock()
        self.ctx.db.session.return_value = nullcontext(s)
        self.library = {n: {"duration_s": 8 + i, "player_id": None} for i, n in enumerate("abc")}
        s.videos.recordings.return_value = self.library
        s.videos.cameras.return_value = {}
        s.court.shots_of.return_value = []
        s.jobs.running.return_value = False
        s.strokes.labelled.side_effect = lambda names: [
            {"filename": n, "fps": 25, "hand": None, "labels": [] if n == "unlabelled" else [shot(1)]} for n in sorted(names)]
        self.enterContext(patch.multiple(cli, CTX=self.ctx, DATA=self.data))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.rows = {n: {**recording(n), "duration_s": self.library[n]["duration_s"], "players": ["same"], "reviewed": [], "split": role}
                     for n, role in zip("abc", PARTITIONS)}
        (self.data.root / "splits").mkdir()
        (self.data.root / "splits" / "recordings.json").write_text(json.dumps(self.rows))
        cli.split_dataset(["--by", "footage", "--freeze"])
        self.plan = splits.load(self.data)

    def test_players_may_cross_footage_may_not(self):
        with self.assertRaisesRegex(ValueError, "independent"):
            partition(self.rows)
        self.rows["d"] = {**self.rows["b"], "source": "d", "session": "c"}
        with self.assertRaisesRegex(ValueError, "conflicting"):
            partition(self.rows, by="footage")

    def test_library_changes(self):
        del self.library["a"]
        self.library["b"]["player_id"] = 4
        self.library.update(new={"duration_s": 60, "player_id": 4}, renamed={"duration_s": 10, "player_id": None})
        self.assertEqual(splits.racket_partition(self.ctx)[0], {"a": "train", "b": "val", "c": "test", "new": "train"})
        self.library["c"]["duration_s"] = 5
        with self.assertRaisesRegex(ValueError, "duration changed"):
            splits.racket_partition(self.ctx)

    def test_strokes_without_reviewed_stretches(self):
        self.library.update(new={"duration_s": 60, "player_id": None}, unlabelled={"duration_s": 61, "player_id": None})
        train = splits.select(self.session, self.plan, {"train"})
        self.assertEqual([v["filename"] for v in train], ["a", "new"])
        self.assertNotIn("reviewed", train[0])
        self.plan["recordings"]["a"]["reviewed"] = [[0, 3]]
        train = splits.select(self.session, self.plan, {"train"})
        self.assertEqual([v.get("reviewed") for v in train], [[[0, 3]], None])

    def test_only_a_lost_evaluation_pose_stops_training(self):
        self.library["new"] = {"duration_s": 60, "player_id": None}
        self.data.poses.mkdir()
        pose = json.dumps({"smooth": [None] * 200, "fps": 25})
        for n in "ab":
            self.data.pose_path(n).write_text(pose)
        with patch.object(experiments.training, "train") as fit, patch.object(experiments.training, "frame_scores", return_value={}), \
                patch.object(experiments.training, "save", lambda net, path, width, rec: path.write_bytes(b"fixture")), \
                patch.object(experiments, "report", return_value=("text", {})):
            cli.train_strokes([])
            self.assertEqual(len(fit.call_args.args[0]), 1)
            self.data.pose_path("b").unlink()
            with self.assertRaises(SystemExit):
                cli.train_strokes([])

    def test_a_model_from_before_the_freeze(self):
        """It may have trained on what is now validation: our validation set cannot compare it with a new one."""
        own = self.data.root / "datasets" / "racket-own"
        (own / "images" / "val").mkdir(parents=True)
        (own / "manifest.json").write_text(json.dumps({"split_hash": self.plan["hash"]}))
        (own.parent / "racket-yolo").mkdir()
        (own.parent / "racket-yolo" / "data.yaml").touch()
        new, current = self.data.root / "new.pt", self.data.models / YoloRacketDetector.FILE
        self.data.models.mkdir()
        for path in (new, current):
            path.write_bytes(path.name.encode())

        def pck(trainer, weights, split, root, diagnostics):
            return {(True, True): .7, (True, False): .8, (False, True): .9, (False, False): .6}[weights == new, root == own], {}, 1, 120
        with patch.object(RacketTrainer, "train", return_value=new), patch.object(RacketTrainer, "pck", pck), \
                patch("ricardovsky.engines.racket.train.training", return_value={}):
            cli.train_racket([])
            self.assertEqual(current.read_bytes(), b"new.pt")
            new.write_bytes(b"worse on ours")
            with patch.object(RacketTrainer, "pck", lambda t, weights, **_: (.5 if weights == new else .7, {}, 1, 120)):
                cli.train_racket([])
        self.assertEqual(current.read_bytes(), b"new.pt")

    def test_each_recording_counts_once(self):
        root = self.data.root / "set"
        for kind in ("images", "labels"):
            (root / kind / "val").mkdir(parents=True)
        for stem in ("long_000001", "long_000002", "long_000003", "short_000001"):
            (root / "images" / "val" / f"{stem}.jpg").touch()
            (root / "labels" / "val" / f"{stem}.txt").write_text("0 .5 .5 .4 .4" + " .5 .5 2" * 5)
        found, missed = MagicMock(orig_shape=(100, 100)), MagicMock(orig_shape=(100, 100))
        for result, box in ((found, [50, 50, 40, 40]), (missed, [5, 5, 4, 4])):
            result.boxes.__len__.return_value = 1
            result.boxes.xywh.cpu().numpy.return_value = np.array([box])
            result.boxes.conf.cpu().numpy.return_value = np.array([.9])
            result.keypoints.xy.cpu().numpy.return_value = np.full((1, 5, 2), 50)
        model = Mock()
        model.predict.side_effect = lambda path, **_: [missed if "short" in path else found]
        out = {}
        with patch("ultralytics.YOLO", return_value=model):
            pck, *_ = RacketTrainer("", root).pck("w.pt", split="val", root=root, diagnostics=out)
        self.assertEqual((pck, out["recordings"]), (.75, [1.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
