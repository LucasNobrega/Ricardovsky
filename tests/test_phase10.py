"""Small synthetic Phase 10 checks. Run in the engine CI environment."""
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from ricardovsky.app import App
from ricardovsky.engines.strokes import (
    decoding,
    kinematics,
    learned,
    supervision,
    train,
)
from ricardovsky.engines.strokes.fusion import FusionParams, FusionStrokeSpotter
from ricardovsky.storage.data_dir import DataDir
from ricardovsky.worker import cli, experiments, stroke_options
from tests.test_strokes import ball_turning, forehand_swing, pose


class Experiments(unittest.TestCase):
    def test_anchors(self):
        p = forehand_swing()
        p[30:60, 11] = np.nan
        p[40:42, 10] = np.nan
        doc = pose(p)
        old = learned.features(doc, "right")
        new = learned.features(doc, "right", True)
        self.assertEqual(old[40, 52], 0)
        self.assertEqual(new[40, 52], 1)
        self.assertEqual(new[40, -1], 0)
        cut = learned.features(pose(p, [41]), "right", True)
        self.assertEqual(cut[40, 52], 0)
        self.assertTrue(np.isfinite(cut).all())

    def test_decoder(self):
        p = np.zeros((70, 2))
        p[5:65, 1] = .9
        p[15:17, 1] = .1
        p[:, 0] = 1 - p[:, 1]
        self.assertEqual(list(decoding.decode(p, [35], .5, 8, 20)), [(5, 35), (35, 65)])
        p[15:17] = [.1, .9]
        p[34] = [.6, .4]
        self.assertEqual(list(decoding.decode(p, [], .5, 8, 20)), [(5, 34), (34, 65)])

    def test_valid_contact(self):
        spot = FusionStrokeSpotter(FusionParams(valid_contacts=True))
        doc, objects = pose(forehand_swing()), ball_turning(50.4, (900, 400))
        row, = spot.detect(doc, objects=objects)
        self.assertEqual(row["contact_from"], "ball")
        self.assertGreaterEqual(row["contact_spread_s"], 0.)
        self.assertAlmostEqual(row["contact_s"], 50.4 / 25, delta=.01)
        body = spot.body(doc, "right", objects)
        body.ball[:, 0] = np.arange(100) * 20
        body.ball[:, 1] = 400
        self.assertIsNone(spot.candidate(body, 50, np.arange(45, 51), np.arange(51, 57), 6, 3, 50))

    def test_merge(self):
        class Forehand(torch.nn.Module):
            def forward(self, x):
                out = torch.zeros(1, len(learned.CLASSES), x.shape[2])
                out[:, 0] = 6
                out[:, 2, 35:65] = 12
                return out

        for travel, expected in [(1000., "net"), (1.15, "both")]:
            params = learned.LearnedParams(candidate_fusion=True, decode_v2=True, wrist_travel=travel)
            spot = learned.HybridStrokeSpotter(params, Forehand())
            row, = spot.detect(pose(forehand_swing()))
            self.assertEqual((row["type"], row["proposal"]), ("forehand", expected))

    def test_group(self):
        args = SimpleNamespace(calibrate="a")
        rows = {n: {"players": [player], "source": n, "session": n, "split": role, "reviewed": [[0, 4]]}
                for n, player, role in [("a", "1", "train"), ("b", "1", "train"), ("c", "2", "validation")]}
        self.assertEqual(stroke_options.reserve({"recordings": rows}, args), {"a", "b"})
        args.calibrate = "c"
        with self.assertRaises(ValueError):
            stroke_options.reserve({"recordings": rows}, args)
        with self.assertRaises(ValueError):
            stroke_options.reserve(None, args)

    def test_cli(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        data = DataDir(root)
        ctx = App(data)
        ctx.db = Mock()
        session = Mock()
        ctx.db.session.return_value = nullcontext(session)
        data.poses.mkdir()
        roles = {"a": "train", "b": "train", "c": "validation", "d": "test"}
        rows = {n: {"players": [n], "source": n, "session": n, "split": role, "duration_s": 4,
                    "reviewed": [[0, 4]]} for n, role in roles.items()}
        session.videos.recordings.return_value = {n: {"duration_s": 4, "player_id": None} for n in roles}
        session.videos.cameras.return_value = {}
        session.videos.viewpoints.return_value = {"c": "front"}
        session.court.shots_of.return_value = []
        label = {"type": "forehand", "start_s": 1., "contact_s": 2., "end_s": 3.}
        session.strokes.labelled.return_value = [{"filename": n, "fps": 25, "hand": "right", "labels": [label]}
                                                 for n in "abc"]
        for n in "abc":
            data.pose_path(n).write_text(json.dumps(pose(forehand_swing())))
        plan = {"recordings": rows, "hash": "fixture"}
        with patch.multiple(cli, DATA=data, CTX=ctx), patch.object(experiments.plans, "load", return_value=plan):
            cli.train_strokes(["--steps", "1", "--speed", "1", "--calibrate", "b", "--prioritize",
                               "--multitask", "--view", "--bio", "--robust", "--graph", "--hard-negatives",
                               "--candidate-fusion", "--decode-v2", "--valid-contacts"])
        store = experiments.registry(data)
        run, = store.records()
        self.assertEqual(run["videos"], {"train": ["a"], "calibration": ["b"], "validation": ["c"]})
        self.assertIn("validation_nll_after", run["calibration_fit"])
        self.assertIn("front", run["events"]["hybrid"]["views"])
        queue = json.loads((store.root / run["run_id"] / "review.json").read_text())
        self.assertEqual({entry["video"] for entry in queue}, {"a"})
        self.assertFalse(store.active.exists())
        store.promote(run["run_id"])
        self.assertEqual(store.active_id(), run["run_id"])

    def test_complete_cycle(self):
        opts = dict.fromkeys(stroke_options.FEATURES, True)
        opts.update(pretrain=1, timed=True)
        doc = pose(forehand_swing())
        x = learned.inputs(FusionStrokeSpotter(), doc, "left", None, opts)
        self.assertEqual(x.shape, (100, kinematics.channels(opts)))
        lab = {"start_s": 1., "end_s": 3., "contact_s": 2., "type": "forehand"}
        self.assertTrue((supervision.contacts([{**lab, "contact_s": None}], 100) == -100).all())
        rows = train.reviewed_examples(doc, "left", [lab], [[0, 4]], encoded=x, multitask=True)
        self.assertEqual(rows[0][1][50, 1], 1)
        net = train.train(rows, steps=3, batch=2, width=8, options=opts)
        fit = supervision.calibrate(net, rows)
        self.assertLessEqual(fit["nll_after"], fit["nll_before"])
        queue = supervision.priorities(net, rows, [("a", 25)])
        self.assertTrue(queue and all(1 <= r["time_s"] < 5 for r in queue))
        record = {"options": opts, "width": 8, "cues": True, "run_id": "fixture"}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "model.pt"
            train.save(net, path, 8, record)
            experiments.validate_checkpoint(path.read_bytes(), record)
            spot = learned.LearnedStrokeSpotter(learned.LearnedParams(weights=str(path)))
            p, t = spot.infer(spot.load(), doc, "left", None)
            np.testing.assert_allclose(p, learned.predict(net, x))
            self.assertTrue(np.isfinite(t).all())


if __name__ == "__main__":
    unittest.main()
