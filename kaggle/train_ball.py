"""The narrower ball net on a Kaggle GPU (TLD-0045): the same training as make train-ball. Nothing to upload: the code
comes from GitHub, RacketVision's clips and the teacher from their pinned Hugging Face revisions.

Kaggle: New Notebook; Settings: Accelerator GPU T4, Internet on; paste this file into a cell; Save Version -> Save & Run
All (it keeps running with the tab closed). When it's done, download ball-tracknet-d32.pt and .json from the version's
Output into data/models/ball-runs/ and run make eval-ball ARGS="--weights ball-runs/ball-tracknet-d32.pt".
After a cut: Add Input: that run's Output, with ball-last.pt in it, and run the same cell again: it goes on from there.
"""
import glob
import os
import shutil
import subprocess
import sys

REVISION = "main"  # a branch or a tag of the repo
WIDTH, HOURS = 32, 8.0  # Kaggle cuts a run at 12 h, or when the week's quota ends
OUT, TMP = "/kaggle/working", "/tmp/ball"  # only OUT is kept: the clips and pictures (about 10 GB) stay out of it

subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", REVISION,
                "https://github.com/LucasNobrega/Ricardovsky", f"{TMP}/code"], check=True)
if last := glob.glob("/kaggle/input/**/ball-last.pt", recursive=True):
    for path in glob.glob(os.path.dirname(last[0]) + "/ball-*"):
        shutil.copy(path, OUT)
subprocess.run([sys.executable, "-m", "ricardovsky.engines.ball.train", "--width", str(WIDTH), "--hours", str(HOURS),
                "--out", OUT, "--rv", f"{TMP}/racketvision", "--cache", f"{TMP}/pictures", "--models", f"{TMP}/models"],
               env={**os.environ, "PYTHONPATH": f"{TMP}/code/src"}, check=True)
