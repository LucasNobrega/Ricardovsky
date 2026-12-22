"""make kaggle-train and make kaggle-status (TLD-0044) against a fake kaggle command, in a temporary folder. Nothing
reaches Kaggle and nothing trains: python -m tests.test_kaggle"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import zipfile
from pathlib import Path
from unittest import mock

from ricardovsky.worker import kaggle

FAKE = f"""#!{sys.executable}
import json, os, shutil, sys
from pathlib import Path
home, args = Path(os.environ["FAKE_KAGGLE"]), sys.argv[1:]
line = " ".join(args)
with open(home / "calls", "a") as f:
    f.write(line + "\\n")
replies = json.loads((home / "replies.json").read_text())
key = max((k for k in replies if line.startswith(k)), key=len)
code, text = replies[key].pop(0) if len(replies[key]) > 1 else replies[key][0]
(home / "replies.json").write_text(json.dumps(replies))
if key == "datasets create" and not code:
    shutil.copytree(args[args.index("-p") + 1], home / "uploaded")
if key == "kernels output":
    shutil.copytree(home / "output", args[args.index("-p") + 1], dirs_exist_ok=True)
print(text)
sys.exit(code)
"""
NOT_FOUND = "404 Client Error: Not Found for url: https://api.kaggle.com/v1/kernels.KernelsApiService/SaveKernel"
PUSHED = "Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/code/someone/x"


def quota(left):
    return [[0, f"resource,used,remaining,total,refreshAt\nGPU,1.00h,{left:.2f}h,30.00h,2026-12-26T00:00:00+00:00\nTPU,0.00h,20.00h,20.00h,"]]


class Setup:
    """A data folder with an exported racket-own, and the fake command first on PATH."""

    def __init__(self, **replies):
        self.root = Path(tempfile.mkdtemp())
        self.home = self.root / "fake"
        self.home.mkdir()
        (self.home / "kaggle").write_text(FAKE)
        (self.home / "kaggle").chmod(0o755)
        self.exports = 0
        self.reply({"config view": [[0, "Configuration values from /x\n- username: someone\n- auth_method: ACCESS_TOKEN"]],
                    "quota": quota(6.1), "datasets status someone/racket-data": [[0, "ready"]],
                    "datasets create": [[0, "Your private Dataset is being created. Please check progress at https://x"]],
                    "datasets status": [[1, "403 Client Error: Forbidden"], [0, "blobs_received"], [0, "ready"]],
                    "kernels status": [[1, "403 Client Error: Forbidden"]], "kernels push": [[0, PUSHED]], "kernels output": [[0, ""]]})

    def reply(self, new):
        path = self.home / "replies.json"
        path.write_text(json.dumps((json.loads(path.read_text()) if path.exists() else {}) | new))

    def export(self):
        self.exports += 1
        own = self.root / "datasets" / "racket-own"
        for split, names in {"train": ["clay_000001", "clay_000009"], "val": ["grass_000004"], "test": ["reserved_000002"]}.items():
            for kind, ext in (("images", "jpg"), ("labels", "txt")):
                (own / kind / split).mkdir(parents=True, exist_ok=True)
                for n in names:
                    (own / kind / split / f"{n}.{ext}").write_text(f"{kind} {n}")
        (own / "manifest.json").write_text(json.dumps({"videos": {"clay.mp4": {"missing": 0}}}))
        (own / "development.json").write_text(json.dumps({"split_hash": None, "development": "abc"}))

    def run(self, fn, *args):
        """(what it printed and exited with, whether it ended without an error)."""
        out, ok = io.StringIO(), True
        env = {"PATH": f"{self.home}:{os.environ['PATH']}", "FAKE_KAGGLE": str(self.home)}
        with mock.patch.dict(os.environ, env), mock.patch.object(kaggle, "WAIT_S", 0), contextlib.redirect_stdout(out):
            try:
                fn(types.SimpleNamespace(root=self.root), *args)
            except SystemExit as e:
                ok = False
                out.write(str(e))
        return out.getvalue(), ok

    def train(self, resume=False):
        return self.run(kaggle.train, self.export, resume)

    def calls(self, start):
        return [c for c in (self.home / "calls").read_text().splitlines() if c.startswith(start)]

    def folder(self):
        return kaggle.latest(self.root / "kaggle")[0]


def notebook(setup, box):
    """Run the generated notebook on the uploaded archive, with a stand-in for the training. Returns the training settings."""
    seen = {}

    class YOLO:
        def __init__(self, model):
            pass

        def train(self, **kw):
            seen.update(kw)
            weights = box / "working" / "runs" / "weights"
            weights.mkdir(parents=True)
            (weights / "best.pt").write_bytes(b"trained")
            return types.SimpleNamespace(save_dir=weights.parent)

    source = "".join(json.loads((setup.folder() / "train.ipynb").read_text())["cells"][0]["source"])
    source = source.replace("/kaggle/input", str(box / "input")).replace("/kaggle/working", str(box / "working"))
    with (mock.patch.dict(sys.modules, ultralytics=types.SimpleNamespace(YOLO=YOLO)), mock.patch("subprocess.run"),
          contextlib.redirect_stdout(io.StringIO())):
        exec(compile(source, "train.ipynb", "exec"), {"__name__": "__main__"})  # noqa: S102 - our own notebook
    return seen


def mount(setup):
    """/kaggle/input as Kaggle shows it: the big dataset with an old racket-own in it, and the new labels."""
    box = Path(tempfile.mkdtemp())
    (box / "working").mkdir()
    for old in ("racket-yolo", "racket-own"):
        (box / "input" / "racket-data" / old / "images" / "train").mkdir(parents=True)
    with zipfile.ZipFile(setup.home / "uploaded" / "current.zip") as z:
        z.extractall(box / "input" / "labels")
    return box


def test_quota():
    s = Setup()
    s.reply({"quota": quota(4.7)})
    out, ok = s.train()
    assert not ok and "4.7 h of GPU quota left" in out and "needs 4.75 h" in out and "refreshes" in out and "December" in out, out
    assert not s.exports and not s.calls("datasets create")
    for left, want in ((4.75, 4.0), (6.1, 5.35), (30, 10.0)):
        s.reply({"quota": quota(left)})
        assert s.run(lambda _, want=want: print(kaggle.hours() == want))[0].endswith("True\n"), left


def test_run():
    s = Setup()
    out, ok = s.train()
    assert ok and "make kaggle-status" in out, out
    assert len(s.calls("datasets status someone/ricardovsky")) == 3  # 403, not ready, ready
    names = zipfile.ZipFile(s.home / "uploaded" / "current.zip").namelist()
    assert sorted(names) == ["racket-current/development.json", "racket-current/images/train/f000000.jpg",
                             "racket-current/images/train/f000001.jpg", "racket-current/images/val/f000000.jpg",
                             "racket-current/labels/train/f000000.txt", "racket-current/labels/train/f000001.txt",
                             "racket-current/labels/val/f000000.txt"], names  # no test frame, no recording's name
    assert "--public" not in s.calls("datasets create")[0]
    meta = json.loads((s.folder() / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["dataset_sources"][0] == "someone/racket-data", meta
    assert meta["title"].lower().replace(" ", "-") == meta["id"].split("/")[1], meta  # else Kaggle renames the notebook

    # the notebook trains on these labels, for the hours that fit; other labels stop it before the training
    box = mount(s)
    assert notebook(s, box)["time"] == 5.35
    assert "racket-current" in (box / "working" / "racket.yaml").read_text() and "racket-own" not in (box / "working" / "racket.yaml").read_text()
    for change in (lambda d: (d / "labels/train/f000001.txt").write_text("older"), lambda d: (d / "images/val/f000000.jpg").unlink()):
        wrong = mount(s)
        change(wrong / "input" / "labels" / "racket-current")
        try:
            notebook(s, wrong)
            raise SystemExit("trained on other labels")
        except AssertionError as e:
            assert "not the labels" in str(e), e

    # while it runs: how to follow it, and no second run on the same quota
    s.reply({"kernels status": [[0, 'someone/x has status "KernelWorkerStatus.RUNNING"']]})
    out, ok = s.run(kaggle.status)
    assert ok and "kaggle kernels logs someone/ricardovsky-racket-" in out and not s.calls("kernels output"), out
    assert "still going" in s.train()[0] and len(s.calls("datasets create")) == 1

    # it ended: weights with another receipt are refused, the right ones give the command that scores them
    s.reply({"kernels status": [[0, 'someone/x has status "KernelWorkerStatus.COMPLETE"']]})
    output = s.home / "output"
    output.mkdir()
    (output / "racket-best.pt").write_bytes(b"other weights")
    (output / "racket-best.json").write_text((box / "working" / "racket-best.json").read_text())
    (output / f"{meta['id'].split('/')[1]}.log").write_text(json.dumps([{"data": "Traceback\n"}, {"data": "the reason\n"}]))
    out, ok = s.run(kaggle.status)
    assert not ok and "No weights that match" in out and "the reason" in out and "--weights" not in out, out
    (output / "racket-best.pt").write_bytes((box / "working" / "racket-best.pt").read_bytes())
    out, ok = s.run(kaggle.status)
    assert ok and f'make train-racket ARGS="--weights {s.folder() / "racket-best.pt"}"' in out, out
    before = len(s.calls("kernels output"))
    assert s.run(kaggle.status)[1] and len(s.calls("kernels output")) == before  # already here


def test_vpn():
    s = Setup()
    s.reply({"kernels push": [[1, NOT_FOUND], [0, PUSHED]]})
    out, ok = s.train()
    assert not ok and "Turn the VPN off" in out and kaggle.RESUME in out and "Client Error" not in out, out
    out, ok = s.train(resume=True)
    assert ok and len(s.calls("datasets create")) == 1 and s.exports == 1 and len(s.calls("kernels push")) == 2, out
    s.reply({"kernels push": [[0, "Kernel push error: see previous output"]]})  # the tool exits with 0 here
    assert not s.train(resume=True)[1]


def test_not_ready():
    s = Setup()
    s.reply({"config view": [[0, "- username: None"]]})
    assert "kaggle auth login" in s.train()[0]
    s = Setup()
    s.reply({"datasets status someone/racket-data": [[1, "403 Client Error: Forbidden"]]})
    out, ok = s.train()
    assert not ok and "make kaggle-racket" in out and not s.exports, out
    with mock.patch.object(kaggle.shutil, "which", return_value=None):
        assert "pip install" in s.train()[0]


if __name__ == "__main__":
    test_quota()
    test_run()
    test_vpn()
    test_not_ready()
    print("test_kaggle: ok")
