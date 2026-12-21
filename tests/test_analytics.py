"""Dashboard contract with a disposable database and synthetic experiment records (TLD-0038)."""
import json
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from ricardovsky.api.analytics import CLASSES
from ricardovsky.api.main import app
from ricardovsky.app import App
from ricardovsky.storage.data_dir import DataDir
from ricardovsky.storage.experiments import fingerprint


class Analytics(unittest.TestCase):
    def setUp(self):
        self.data = DataDir(self.enterContext(tempfile.TemporaryDirectory()))
        self.ctx = App(self.data)
        self.enterContext(patch.object(App, "get", return_value=self.ctx))
        self.client = self.enterContext(TestClient(app))
        self.con = self.ctx.db.connect()
        self.addCleanup(self.con.close)

    def snapshot(self):
        response = self.client.get("/api/analytics")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        return response.json()

    def library(self):
        with self.con:
            self.con.executemany("INSERT INTO videos(id, filename, fps, duration_s, width, height) VALUES(?,?,25,30,10,10)",
                                 enumerate(["a.mp4", "b.mp4", "secret.mp4", "outside.mp4"], 1))
            self.con.execute("INSERT INTO players(id, name, hand) VALUES(1, 'Player', 'left')")
            self.con.execute("UPDATE videos SET player_id = 1, camera = 'behind' WHERE id = 1")
            self.con.executescript("""
                INSERT INTO stroke_sets(id,video_id,name,source,is_best,params) VALUES
                  (1,1,'Old','manual',0,NULL), (2,1,'Live','manual',0,NULL), (3,1,'Auto','auto',1,'{}'),
                  (4,3,'Test','manual',1,NULL);
                INSERT INTO strokes(set_id,type,start_s,end_s,contact_s) VALUES
                  (1,'serve',0,1,0.4), (2,'forehand',1,2,1.3), (2,'forehand',3,4,NULL),
                  (3,'serve',1,2,1.3), (4,'backhand',1,2,1.3);
                INSERT INTO labels(task,video_id,frame,status,objects,source)
                  VALUES('racket',1,3,'done','[]','manual'), ('racket',1,5,'skipped','[]','manual');
            """)

    def freeze(self):
        root = self.data.root / "splits"
        root.mkdir()
        with self.ctx.db.session(read_only=True) as session:
            library = session.videos.recordings()
        doc = {"schema": 1, "seed": 0, "recordings": {
            name: {**library[name], "players": [role], "session": role, "source": role, "split": role, "reviewed": [[1, 6]]}
            for name, role in zip(["a.mp4", "b.mp4", "secret.mp4"], ["train", "validation", "test"])}}
        doc["hash"] = fingerprint(doc)
        (root / "frozen.json").write_text(json.dumps(doc))
        return doc["hash"]

    def run_record(self, index, split=None, inputs="inputs"):
        run = f"20261221T000000Z-{index:08x}"
        folder = self.data.root / "experiments" / "strokes" / run
        folder.mkdir(parents=True)
        role = "validation" if split else "test"
        matrix = {a: {b: int(a == b) for b in CLASSES} for a in CLASSES}
        doc = {"run_id": run, "schema": 1, "status": "completed", "seed": 4, "split_hash": split,
               "protocol": {"coverage": "reviewed"}, "datasets": {role: inputs}, "sources": {"secret.mp4": {}},
               "spotters": {"weights": "/private/weights"}, role: {"f1": {"serve": 0}, "accuracy": 0, "frames": 30},
               "events": {"learned": {"timed_confusion": matrix, "joint_f1": 0.81}}}
        path = folder / "manifest.json"
        path.write_text(json.dumps(doc))
        return path

    def test_reviewed_intervals(self):
        self.library()
        url = "/api/videos/1/reviewed"
        initial = self.client.get(url).json()
        self.assertEqual(initial["state"], "staged")
        for bad in ([[0, 1.5]], [[-1, 1]], [[0, 31]], [[1, 2], [1, 3]], [[2, 3], [0, 1]], [[True, 3]]):
            res = self.client.put(url, json={"version": initial["version"], "reviewed": bad})
            self.assertEqual(res.status_code, 422, bad)
        body = {"version": initial["version"], "reviewed": [[0, 2], [2, 5], [10, 12]]}
        self.assertEqual(self.client.put(url, json=body).json()["reviewed"], [[0, 5], [10, 12]])
        self.assertEqual(self.client.put(url, json=body).status_code, 409)
        self.assertEqual(self.snapshot()["videos"][0]["reviewed"], 7)
        draft = self.data.root / "splits" / "recordings.json"
        draft.write_text(json.dumps({"a.mp4": {"duration_s": 30, "reviewed": [[0, 5]], "source": "practice"}}))
        current = self.client.get(url).json()
        self.assertEqual(current["state"], "draft")
        self.assertEqual(self.client.put(url, json={"version": current["version"], "reviewed": []}).status_code, 200)
        self.assertEqual(json.loads(draft.read_text())["a.mp4"], {"duration_s": 30, "reviewed": [], "source": "practice"})

    def test_locked_coverage_and_export(self):
        self.library()
        sha = self.freeze()
        url = "/api/videos/1/reviewed"
        state = self.client.get(url).json()
        self.assertEqual(state["state"], "frozen")
        self.assertEqual(self.client.put(url, json={"version": state["version"], "reviewed": []}).status_code, 409)
        self.assertEqual(self.client.get("/api/videos/3/reviewed").json(), {"state": "unavailable", "reviewed": []})
        path = self.data.root / "datasets" / "racket-own" / "manifest.json"
        path.parent.mkdir(parents=True)
        doc = {"videos": {"b.mp4": {"split": "val", "objects": 19, "frames": 16},
                          "secret.mp4": {"split": "test", "objects": 76543, "frames": 600}}}
        path.write_text(json.dumps(doc))
        self.assertEqual(self.snapshot()["diagnostics"]["racket"]["state"], "stale")
        path.write_text(json.dumps({**doc, "split_hash": sha}))
        data = self.snapshot()["diagnostics"]
        self.assertEqual(data["groups"]["validation"], 1)
        self.assertEqual(data["racket"]["counts"]["val"], {"videos": 1, "objects": 19, "frames": 16})
        self.assertNotIn("76543", json.dumps(data))

    def test_per_video_errors(self):
        self.library()
        path = self.run_record(0, self.freeze())
        doc = json.loads(path.read_text())
        doc["videos"] = {"validation": ["a.mp4", "b.mp4", "secret.mp4"]}
        event = doc["events"]["learned"]
        event["videos"] = {n: {"labels": 8, "correct_type": 3, "all_confusion": event["timed_confusion"]}
                           for n in doc["videos"]["validation"]}
        path.write_text(json.dumps(doc))
        rows = self.snapshot()["runs"][0]["events"]["learned"]["videos"]
        self.assertEqual([v["name"] for v in rows], ["b.mp4"])
        self.assertEqual(rows[0]["all_matrix"][0][0], 1)
        del doc["events"]
        path.write_text(json.dumps(doc))
        path.with_name("report.md").write_text("# hybrid on the held-out videos\n"
                                               "| b.mp4 | 0.60 | 0.50 | 0.55 | 3/4 | 8 |\n"
                                               "| secret.mp4 | 0.60 | 0.50 | 0.55 | 3/4 | 8 |\n"
                                               "| b.mp4 | ±0.15 s | 0.80 | 0.90 | 0.85 | 12 ms | 9 |")
        rows = self.snapshot()["runs"][0]["events"]["hybrid"]["videos"]
        self.assertEqual([v["matches"] for v in rows], [4, 9])
        self.assertEqual(rows[0]["correct_type"], 3)

    def test_empty(self):
        self.assertEqual(self.snapshot()["videos"], [])
        self.assertFalse((self.data.root / "experiments").exists())
        self.assertEqual(self.client.post("/api/analytics").status_code, 405)
        for url in ("/", "/label", "/training", "/analytics"):
            page = self.client.get(url)
            self.assertIn('href="/analytics"', page.text)
            self.assertEqual(page.headers["cache-control"], "no-cache")

    def test_manual_selection(self):
        self.library()
        row = self.snapshot()["videos"][0]
        self.assertEqual(row["counts"], {"forehand": 2})
        self.assertEqual((row["timed"], row["racket_frames"], row["hand"]), (1, 1, "left"))
        with self.con:
            self.con.execute("UPDATE stroke_sets SET is_best = 0 WHERE id = 3")
            self.con.execute("UPDATE stroke_sets SET is_best = 1 WHERE id = 1")
        self.assertEqual(self.snapshot()["videos"][0]["counts"], {"serve": 1})

    def test_split_scope_and_runs(self):
        self.library()
        sha = self.freeze()
        self.run_record(0)
        self.run_record(1, sha)
        self.run_record(2, sha)
        self.run_record(3, sha, "other")
        data = self.snapshot()
        self.assertNotIn("secret", json.dumps(data))
        self.assertNotIn("private", json.dumps(data))
        self.assertEqual([v["filename"] for v in data["videos"]], ["a.mp4", "b.mp4"])
        self.assertEqual(data["partitions"]["test"], {"players": 1, "videos": 1, "reviewed": 5})
        other, a, b = data["runs"]
        self.assertEqual(a["comparison"], b["comparison"])
        self.assertNotEqual(other["comparison"], a["comparison"])
        self.assertEqual(a["f1"]["serve"], 0)
        self.assertIsNone(a["f1"]["forehand"])
        self.assertEqual(a["events"]["learned"]["matrix"][1][1], 1)
        with self.con:
            self.con.execute("UPDATE videos SET duration_s=10 WHERE id=3")
        self.assertEqual(self.snapshot(), {"state": "invalid"})

    def test_historical_report(self):
        path = self.run_record(1)
        doc = json.loads(path.read_text())
        del doc["events"]
        path.write_text(json.dumps(doc))
        table = ["# fusion on the held-out videos", "", "## Classification", "", "| | " + " | ".join(CLASSES) + " |", "|---" * 7 + "|"]
        table += [f"| {name} | 2 | 0 | 1 | 0 | 0 | 0 |" for name in CLASSES]
        report = path.with_name("report.md")
        report.write_text("\n".join(table))
        self.assertEqual(self.snapshot()["runs"][0]["events"]["fusion"]["matrix"][0][2], 1)
        report.write_text("\n".join(table[:-1]))
        self.assertEqual(self.snapshot()["runs"][0]["events"], {})

    def test_incomplete_files(self):
        self.run_record(1).write_text("{")
        self.assertEqual(self.snapshot()["runs"][0]["status"], "unreadable")
        (self.data.root / "splits").mkdir()
        (self.data.root / "splits" / "recordings.json").write_text("{}")
        self.assertEqual(self.snapshot(), {"state": "draft"})


if __name__ == "__main__":
    unittest.main()
