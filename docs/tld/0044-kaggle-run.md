# TLD-0044: Train the racket model on Kaggle with one command

**Status:** Implemented · **Date:** 2026-12-23 · **PR:** [#151](https://github.com/LucasNobrega/Ricardovsky/pull/151) · **Issue:** [#150](https://github.com/LucasNobrega/Ricardovsky/issues/150)

## Goal
Three runs on a free Kaggle GPU each took browser steps or a hand-written script, and one was wasted on old labels. Follows [TLD-0027](0027-own-racket-dataset.md).

## Design
```
make kaggle-train                        quota -> export -> upload our labels -> wait until ready -> start the notebook
make kaggle-train ARGS=--resume          start the notebook on the last upload, after a failed start
make kaggle-status                       running: how to follow it; ended: download, check, print the scoring command
```
- **Only our labels go up**, train and validation frames (about 200 MB) under neutral file names. The test frames never do. RacketVision stays in the private dataset `racket-data`, uploaded once from the `make kaggle-racket` zip.
- **A new private dataset for each run.** A new version of an old one was once mounted in its old version. Old ones pile up on Kaggle until deleted there by hand.
- **The notebook is `kaggle/train_racket.py`** with one line filled in: the frame counts, the hash of the labels, the receipt and the hours. It checks them before training. The big dataset holds an older `racket-own`, so ours is called `racket-current` there.
- **The training time is the quota left minus 0.75 h**, at most 10 h. Setup and the last validation took 0.07 to 0.27 h in three runs. A second run is refused while the last one started here is going, because both would use the same quota. A notebook started by hand is not seen.
- **Under 4 h of training is refused**, with the time the quota refreshes. In the two runs with a full record, the best validation score so far (box plus pose mAP50-95) was 95 and 98 % of its final value at 3 h, and 98 and 99 % at 4 h.
- **A 404 when saving the notebook** means a VPN: it says to turn it off. The upload is kept for `--resume`.
- **Nothing is scored or promoted.** That needs the local GPU: `make train-racket ARGS="--weights ..."`.
- The `kaggle` tool is not a dependency: without it, the command prints the line that installs it. The account name comes from `kaggle config view`. No token is read.

## Alternatives considered
- **Kaggle's Python package:** a dependency in the engine's environment, and it loads the token into our process.
- **Waiting for the end in one long command:** it would have to survive hours of sleep and network loss. Two short commands do not.

## Risks
- With a frozen split, `make train-racket` compares the receipt with the current export. Running `make dataset-racket` on changed labels before scoring makes it refuse the weights.
- The messages of the `kaggle` tool are read as text (version 2.2.6). A new wording stops the command, with the tool's own answer shown.

## Acceptance criteria
- [x] `tests/test_kaggle.py`, with a fake `kaggle`: the quota rule, 403 then ready, the 404, the label check in the generated notebook, no test frames in the archive, a wrong receipt
- [ ] one real run, from `make kaggle-train` to the scored weights
