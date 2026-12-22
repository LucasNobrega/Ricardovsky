"""Train the racket model on a free Kaggle GPU (TLD-0044): make kaggle-train starts a run, make kaggle-status follows it.

Everything goes through the kaggle command line tool and its own login. Nothing here reads a token."""
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ricardovsky.storage.experiments import digest

SCRIPT = Path(__file__).parents[3] / "kaggle" / "train_racket.py"
BASE = "racket-data"  # the RacketVision part, uploaded once from make kaggle-racket's zip
MAX_HOURS = 10.0  # Kaggle cuts a run at 12 h
MARGIN_HOURS = 0.75  # setup and last validation took 0.07 to 0.27 h over three runs
MIN_HOURS = 4.0  # two earlier runs were within 2 % of their best validation score by then, and up to 5 % below it at 3 h
WAIT_S, WAITS = 15, 60  # a new dataset takes minutes to be ready
RESUME = "make kaggle-train ARGS=--resume"
INSTALL = ("python3 -m venv ~/.local/share/kaggle-cli && ~/.local/share/kaggle-cli/bin/pip install -q kaggle"
           " && mkdir -p ~/.local/bin && ln -sf ~/.local/share/kaggle-cli/bin/kaggle ~/.local/bin/kaggle")


def kaggle(*args):
    """(worked, what it printed) for one kaggle command."""
    if not shutil.which("kaggle"):
        sys.exit(f"the kaggle command is not installed. Install it with:\n  {INSTALL}\nthen log in once: kaggle auth login")
    r = subprocess.run(["kaggle", *args], check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return r.returncode == 0, r.stdout.strip()


def user():
    ok, out = kaggle("config", "view")
    name = re.search(r"^- username: (\S+)$", out, re.MULTILINE)
    if not ok or not name or name[1] == "None":
        sys.exit("kaggle is not logged in. Run: kaggle auth login")
    return name[1]


def hours():
    """The training time that fits this week's GPU quota, or exit when it is too short to be useful."""
    _, out = kaggle("quota", "-v")
    gpu = re.search(r"^GPU,[^,]*,([\d.]+)h,[^,]*,(\S*)", out, re.MULTILINE)
    if not gpu:
        sys.exit(f"cannot read the GPU quota from kaggle quota (it needs version 2 of the tool):\n{out}")
    left = float(gpu[1])
    fits = min(MAX_HOURS, round(left - MARGIN_HOURS, 2))
    if fits < MIN_HOURS:
        when = f"{datetime.fromisoformat(gpu[2]).astimezone():%A %d %B at %H:%M}" if gpu[2] else "on a day Kaggle does not give"
        sys.exit(f"{left:.1f} h of GPU quota left, and a useful run needs {MIN_HOURS + MARGIN_HOURS:.2f} h. The quota refreshes {when}.")
    print(f"{left:.1f} h of GPU quota left: training for at most {fits:.2f} h", flush=True)
    return fits


def latest(root):
    """(folder, run.json) of the newest run started here, or (None, None)."""
    found = max(root.glob("run-*/run.json"), default=None)
    return (found.parent, json.loads(found.read_text())) if found else (None, None)


def state(kernel):
    """(QUEUED, RUNNING, COMPLETE, ERROR...; None when Kaggle does not know the notebook, what it printed)."""
    ok, out = kaggle("kernels", "status", kernel)
    m = re.search(r'has status "(?:\w+\.)?(\w+)"', out)
    return m[1] if ok and m else None, out


def pack(own, archive):
    """Our train and val frames into archive, never the test ones, under neutral names. Returns what the notebook must find."""
    labels, counts = sha256(), {}
    with zipfile.ZipFile(archive, "w") as z:
        for split in ("train", "val"):
            images = sorted((own / "images" / split).glob("*.jpg"))
            counts[split] = len(images)
            for i, image in enumerate(images):
                text = (own / "labels" / split / f"{image.stem}.txt").read_bytes()
                labels.update(text + b"\0")
                z.write(image, f"racket-current/images/{split}/f{i:06}.jpg")
                z.writestr(f"racket-current/labels/{split}/f{i:06}.txt", text)
        z.write(own / "development.json", "racket-current/development.json")
    return {"counts": counts, "labels": labels.hexdigest(), "receipt": json.loads((own / "development.json").read_text())}


def upload(own, root, name):
    """Our labels as a new private dataset: a new version of an old one was once mounted in its old version."""
    lost = sum(v["missing"] for v in json.loads((own / "manifest.json").read_text())["videos"].values())
    if lost:
        sys.exit(f"{lost} labelled frames could not be decoded (see the list above). Nothing was uploaded.")
    stamp = f"{datetime.now():%Y%m%d-%H%M}"
    run = {"dataset": f"{name}/ricardovsky-racket-labels-{stamp}", "kernel": f"{name}/ricardovsky-racket-{stamp}", "stamp": stamp}
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        run |= pack(own, Path(tmp) / "current.zip")
        if not run["counts"]["train"]:
            sys.exit("no labelled training frames to upload")
        (Path(tmp) / "dataset-metadata.json").write_text(json.dumps(
            {"id": run["dataset"], "title": f"Ricardovsky racket labels {stamp}", "licenses": [{"name": "other"}]}))
        print(f"uploading {run['counts']} frames, {(Path(tmp) / 'current.zip').stat().st_size / 1e6:.0f} MB", flush=True)
        ok, out = kaggle("datasets", "create", "-q", "-p", tmp)
        if not ok or "is being created" not in out:
            sys.exit(f"the upload failed, run make kaggle-train again:\n{out}")
    folder = root / f"run-{stamp}"
    folder.mkdir()
    (folder / "run.json").write_text(json.dumps(run, indent=1))
    return folder, run


def wait_ready(dataset):
    for _ in range(WAITS):
        ok, out = kaggle("datasets", "status", dataset)  # it fails with a 403 just after the creation
        if ok and "ready" in out.split():
            return
        if ok and "failed" in out.split():
            sys.exit("Kaggle could not process the upload. Run make kaggle-train again.")
        time.sleep(WAIT_S)
    sys.exit(f"the uploaded dataset is still not ready ({out}). Try later: {RESUME}")


def push(folder, run, name, limit):
    """kaggle/train_racket.py as a private notebook that knows its labels and its time limit, saved and started."""
    settings = {k: run[k] for k in ("counts", "labels", "receipt")} | {"hours": limit}
    head, mark, tail = SCRIPT.read_text().partition("\nRUN = None")
    assert mark, f"no RUN line in {SCRIPT}"
    code = f"{head}\nRUN = {settings!r}{tail}"
    (folder / "train.ipynb").write_text(json.dumps({
        "nbformat": 4, "nbformat_minor": 4, "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
        "cells": [{"cell_type": "code", "source": code.splitlines(True), "metadata": {}, "execution_count": None, "outputs": []}]}))
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": run["kernel"], "title": f"Ricardovsky racket {run['stamp']}", "code_file": "train.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{name}/{BASE}", run["dataset"]]}))
    _, out = kaggle("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4")
    if "successfully pushed" in out:
        return print(f"{out}\nHow it is going, and the weights when it has ended: make kaggle-status")
    if re.search(r"\b404\b", out):
        sys.exit("Kaggle answered 404 when saving the notebook. It does that behind a VPN, while reading and uploads work.\n"
                 f"Turn the VPN off, then run: {RESUME} (the labels are not uploaded again)")
    sys.exit(f"Kaggle did not start the notebook:\n{out}\nTo try again without a new upload: {RESUME}")


def train(data, export, resume=False):
    """Export, upload and start. export() rewrites data/datasets/racket-own; resume starts the last upload instead."""
    root, name = data.root / "kaggle", user()
    folder, run = latest(root)
    now = state(run["kernel"])[0] if run else None
    if now in ("QUEUED", "RUNNING"):
        sys.exit("the last run is still going and uses the same quota. See make kaggle-status.")
    if resume and (not run or now):
        sys.exit("nothing to resume: " + ("the last upload already ran, see make kaggle-status" if run else "no upload yet, run make kaggle-train"))
    limit = hours()
    if not resume:
        ok, out = kaggle("datasets", "status", f"{name}/{BASE}")
        if not ok or "ready" not in out.split():
            sys.exit(f"cannot find your private Kaggle dataset {BASE} ({out}).\nOnce only: run make kaggle-racket, then upload "
                     f"data/kaggle/racket-data.zip at kaggle.com/datasets as a private dataset called {BASE}.")
        export()
        folder, run = upload(data.root / "datasets" / "racket-own", root, name)
    wait_ready(run["dataset"])
    push(folder, run, name, limit)


def verified(folder, run):
    """The weights are whole and were trained on this run's labels."""
    best, receipt = folder / "racket-best.pt", folder / "racket-best.json"
    return best.is_file() and receipt.is_file() and json.loads(receipt.read_text()) == {**run["receipt"], "sha256": digest(best.read_bytes())}


def status(data):
    """How the last run is going. When it has ended: its weights, receipt and log, checked, and the command that scores them."""
    folder, run = latest(data.root / "kaggle")
    if not run:
        sys.exit("no run yet: make kaggle-train starts one")
    kernel = run["kernel"]
    if not verified(folder, run):
        now, out = state(kernel)
        print(out)
        if now is None:
            sys.exit(f"If the notebook never started: {RESUME}")
        if now in ("QUEUED", "RUNNING"):
            return print(f"Follow its log: kaggle kernels logs {kernel} -f")
        ok, out = kaggle("kernels", "output", kernel, "-p", str(folder), "-o", "-q", "--file-pattern", r"^racket(-best\.(pt|json)|\.yaml)$")
        if not ok:
            sys.exit(f"the download failed, run make kaggle-status again:\n{out}")
        if not verified(folder, run):
            print(f"No weights that match this run's labels. Everything Kaggle gave is in {folder}. The end of its log:")
            log = folder / f"{kernel.split('/')[1]}.log"
            sys.exit("".join(line["data"] for line in json.loads(log.read_text()))[-1500:] if log.is_file() else "(no log)")
    print(f"The weights match this run's labels. To score them, and promote them only if better (GPU, no job running):\n"
          f'  make train-racket ARGS="--weights {folder / "racket-best.pt"}"')
