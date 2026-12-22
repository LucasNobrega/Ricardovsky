"""TLD-0036. Temporary registry, fake library, no training, inference, worker or live DB."""
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

from ricardovsky.app import App
from ricardovsky.engines.strokes.train import save as REAL_SAVE
from ricardovsky.storage import experiments as storage
from ricardovsky.storage.data_dir import DataDir
from ricardovsky.storage.repos import VideoRepo
from ricardovsky.worker import cli, experiments


class StoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = DataDir(tmp.name)
        self.store = experiments.registry(self.data)
        self.store.validate = Mock()
        self.active = self.store.active
        self.meta = self.active.with_suffix(".json")

    def candidate(self, content):
        with self.store.run({}) as folder:
            (folder / (self.active.name + ".part")).write_bytes(content)
        return folder.name

    def test_overlapping_runs(self):
        with self.store.run({}) as first, self.store.run({}) as second:
            self.assertNotEqual(first, second)
            for folder in (first, second):
                (folder / (self.active.name + ".part")).write_bytes(folder.name.encode())
        self.assertEqual(len(list(self.store.records())), 2)

    def test_camera_schema_lookup(self):
        con = sqlite3.connect(":memory:")
        self.addCleanup(con.close)
        self.assertEqual(VideoRepo(con).cameras(), {})
        con.executescript("PRAGMA user_version=9; CREATE TABLE videos(filename, camera); INSERT INTO videos VALUES('a','side');")
        con.execute("PRAGMA query_only=ON")
        self.assertEqual(VideoRepo(con).cameras(), {"a": "side"})

    def test_first_install_and_rollback(self):
        with self.assertRaisesRegex(ValueError, "no previous"):
            self.store.rollback()
        first = self.candidate(b"one")
        self.store.promote(first)
        self.store.promote(first)
        self.assertEqual(self.store.active_id(), first)
        self.store.rollback()
        self.assertFalse(self.active.exists() or self.meta.exists())

    def test_switch_pair_and_legacy(self):
        self.active.parent.mkdir()
        self.active.write_bytes(b"legacy")
        first, second = self.candidate(b"one"), self.candidate(b"two")
        self.assertNotEqual(first, second)
        self.store.promote(first)
        metadata = self.meta.read_bytes()
        self.store.rollback()
        self.assertEqual(self.active.read_bytes(), b"legacy")
        self.assertFalse(self.meta.exists())
        self.store.promote(first)
        self.store.promote(second)
        self.store.rollback()
        self.assertEqual((self.active.read_bytes(), self.meta.read_bytes()), (b"one", metadata))
        self.active.write_bytes(b"manually replaced")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.store.rollback()

    def test_interruption_and_invalid_candidates(self):
        with self.assertRaises(KeyboardInterrupt), self.store.run({}) as folder:
            with self.assertRaisesRegex(ValueError, "not complete"):
                self.store.promote(folder.name)
            raise KeyboardInterrupt
        self.assertEqual(self.store.read(folder.name)["status"], "failed")
        with self.assertRaisesRegex(ValueError, "not complete"):
            self.store.promote(folder.name)
        run = self.candidate(b"one")
        (self.store.root / run / self.active.name).write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.store.promote(run)
        self.assertFalse(self.active.exists())
        with self.assertRaisesRegex(ValueError, "invalid run"):
            self.store.promote("../models")
        (folder / "manifest.json").write_text("{")
        self.assertIn("unreadable", [r["status"] for r in self.store.records()])

    def test_failed_install_restores_pair(self):
        first, second = self.candidate(b"one"), self.candidate(b"two")
        self.store.promote(first)
        replace = storage.replace

        def fail(path, content):
            if path == self.active:
                raise OSError("disk full")
            replace(path, content)

        with patch.object(storage, "replace", fail), self.assertRaisesRegex(OSError, "disk full"):
            self.store.promote(second)
        self.assertEqual(self.active.read_bytes(), b"one")
        self.assertEqual(self.store.active_id(), first)
        self.store.rollback()
        self.assertFalse(self.active.exists())

    def test_recover_after_checkpoint_rename(self):
        first, second = self.candidate(b"one"), self.candidate(b"two")
        self.store.promote(first)
        with patch.object(self.store, "_recover", side_effect=[None, KeyboardInterrupt]), self.assertRaises(KeyboardInterrupt):
            self.store.promote(second)
        self.assertTrue(self.store.pending.exists())
        self.store.rollback()
        self.assertEqual(self.store.active_id(), first)
        self.assertFalse(self.store.pending.exists())

    def test_exports(self):
        run = self.candidate(b"checkpoint")
        out = self.data.root / "export.pt"
        self.store.export(run, out)
        self.assertEqual(out.read_bytes(), b"checkpoint")
        self.assertEqual(json.loads(out.with_suffix(".json").read_text())["run_id"], run)
        alias = self.data.root / "alias"
        alias.symlink_to(self.active.parent)
        for invalid in (out, self.store.root / "a.pt", self.active, alias / "a.pt", out.with_suffix(".json")):
            with self.assertRaises(ValueError):
                self.store.export(run, invalid)

    def test_checkpoint_compatibility(self):
        # Tiny untrained CPU fixture, no forward pass.
        store = experiments.registry(self.data)
        record = {"width": 2, "cues": False}
        with store.run(record) as folder:
            net = experiments.learned.network(width=2)
            experiments.training.save(net, folder / (store.active.name + ".part"), 2, record)
        store.promote(folder.name)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            store.promote(self.candidate(b"wrong format"))
        self.assertEqual(store.active_id(), folder.name)


class CommandTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data = self.data = DataDir(tmp.name)
        self.store = experiments.registry(data)
        data.models.mkdir()
        data.poses.mkdir()
        self.store.active.write_bytes(b"deployed")
        self.meta = self.store.active.with_suffix(".json")
        self.meta.write_text("{}")
        self.ctx = App(data)
        self.ctx.db = Mock()
        session = Mock()
        self.ctx.db.session.return_value = nullcontext(session)
        session.videos.cameras.return_value = {"a": "side", "b": "behind"}
        session.court.shots_of.return_value = []
        self.label = {"type": "serve", "start_s": 0, "end_s": 0.7, "contact_s": 0.4}
        session.strokes.labelled.return_value = [{"filename": n, "hand": "right", "fps": 25, "labels": [self.label]} for n in "ab"]
        for name in "ab":
            data.pose_path(name).write_text(json.dumps({"fps": 25, "smooth": [[[k, k * 2] for k in range(17)]] * 20}))
        self.enterContext(patch.multiple(cli, CTX=self.ctx, DATA=data))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.trainer = self.enterContext(patch.object(experiments.training, "train"))
        self.enterContext(patch.object(experiments.training, "frame_scores", return_value={"accuracy": 0, "frames": 20, "f1": {"serve": 0}}))
        self.enterContext(patch.object(experiments.training, "save", lambda net, path, width, rec: path.write_bytes(b"fixture")))
        self.enterContext(patch.object(experiments, "prediction", return_value={"name": "a", "fps": 25, "labels": [self.label], "pred": []}))

    def tearDown(self):
        self.assertEqual(self.store.active.read_bytes(), b"deployed")
        self.assertEqual(self.meta.read_bytes(), b"{}")
        self.ctx.db.session.assert_called_with(read_only=True)

    def test_full_and_holdouts(self):
        cli.train_strokes([])
        cli.train_strokes(["--test", "a"])
        cli.train_strokes(["--test-camera", "side", "--seed", "7"])
        self.assertEqual(self.trainer.call_args.kwargs["seed"], 7)
        records = list(self.store.records())
        self.assertEqual(len(records), 3)
        self.assertEqual(sum("test" in r for r in records), 2)
        held = [r for r in records if "test" in r]
        self.assertIn("change from first: +0.000", experiments.compare(held))
        for r in held:
            self.assertEqual(r["videos"], {"train": ["b"], "test": ["a"]})
            self.assertIn("hybrid", (self.store.root / r["run_id"] / "report.md").read_text())
        cli.list_experiments([])
        cli.compare_experiments([r["run_id"] for r in held])
        held[0]["protocol"]["event_scoring"] = "changed"
        self.assertNotIn("change from first", experiments.compare(held))
        self.label["start_s"] = 0.05
        cli.train_strokes(["--test", "a"])
        changed = experiments.compare(list(self.store.records()))
        self.assertIn("different test inputs", changed)
        self.assertNotIn("change from first", changed)

    def test_cli_release_with_untrained_fixture(self):
        # Exercise the real checkpoint serializer with the complete run metadata.
        self.trainer.return_value = experiments.learned.network()
        with patch.object(experiments.training, "save", REAL_SAVE):
            cli.train_strokes(["--test", "a"])
        run = next(self.store.records())["run_id"]
        cli.promote_model([run])
        self.assertEqual(self.store.active_id(), run)
        cli.rollback_model([])

    def test_missing_requested_holdout(self):
        for args in (["--test", "missing"], ["--test-camera", "court"], ["--test", "a", "--test", "b"]):
            with self.assertRaises(SystemExit):
                cli.train_strokes(args)
        self.trainer.assert_not_called()
        self.assertTrue(all(r["status"] == "failed" for r in self.store.records()))

    def test_trainer_error(self):
        self.trainer.side_effect = RuntimeError("fixture failure")
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            cli.train_strokes([])
        self.assertEqual(next(self.store.records())["status"], "failed")

    def test_input_drift(self):
        self.trainer.side_effect = lambda *a, **kw: self.data.pose_path("a").write_text("{}")
        with self.assertRaises(SystemExit):
            cli.train_strokes(["--test", "a"])
        self.assertIn("changed during training", next(self.store.records())["error"])


if __name__ == "__main__":
    unittest.main()
