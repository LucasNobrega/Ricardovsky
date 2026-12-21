# TLD-0027: Our racket labels into training, export, split, promote

**Status:** Implemented · **Date:** 2026-12-20 · **PR:** [#66](https://github.com/LucasNobrega/Ricardovsky/pull/66)

## Goal
The racket model is trained on RacketVision's broadcast clips alone. The owner's footage (practice courts, court-level and phone cameras) looks different, and the handle keypoint is right only 41 % of the time. This ticket turns the labels from the Training data page ([TLD-0026](0026-training-data-page.md)) into a dataset, trains on both sets, and replaces the model only when it does better on our own footage. It's the loop in [mlops.md](../mlops.md), first for the racket. Roadmap: the tools track, feeding phase 10 (strokes v2).

## Scope
**In:**
- `make dataset-racket`: the `labels` table to a YOLO pose dataset in `data/datasets/racket-own/`, split by video;
- `make train-racket` trains on RacketVision plus `racket-own` when it exists, and scores both test sets;
- promotion: the new weights replace `racket-yolo26s-pose.pt` only if their PCK on our test set beats the current model's; the old weights stay as `.prev.pt`;
- the model's `.json`: datasets with counts and hashes, commit, training settings, metrics per test set.

**Out:**
- training from the page (a worker job; later, once training is routine);
- other tasks' exports (ball, court): each comes with its own task;
- an experiment tracker (MLflow, W&B): the `.json` and the PR carry what a single owner needs.

## Design
```
labels (task = racket, status = done) ──> RacketExport.write(out)
  per video: split = test | val | train
    test: the videos the owner marks in [labelling] racket_test (filenames); else a stable hash of the filename
      puts ~20 % of the videos there
    val: 10 % of the rest, by the same hash
  per frame: decode with OpenCV (the page's decode) -> images/<split>/<video>_<frame>.jpg (1280 px wide, like
    RacketVision's), labels/<split>/<same>.txt: "0 cx cy w h  x y v x 5" normalised; a null point is "0 0 0"
  data.yaml, manifest.json {frames, objects, per video, hash of the label files}

RacketTrainer.train(datasets=[racketvision, racket-own])  data.yaml with both train and val dirs
RacketTrainer.pck(weights, split) on racketvision/test and on racket-own/test
promote(): new PCK on racket-own/test > current's -> move the current to .prev.pt, write the new .pt and .json;
  else keep both and say so. Without racket-own/test: RacketVision's test decides, as today.
```
- **Split by video, stable:** a video's frames never cross splits. A video keeps its split as labels grow, so the test set only gains frames. The owner can name test videos in the settings, for example their own recordings (#53).
- **Null points** are written with visibility 0, which ultralytics leaves out of the keypoint loss. A racket with a box and no points still trains the detector.
- **Frames with nothing in them** (`done`, `[]`) are written with an empty label file: negatives that teach the model what isn't a racket.
- **Skipped frames** are never written.
- The export is idempotent: it rewrites `racket-own/` from the table each time.

## Alternatives considered
- **Fine-tune the current model on our labels alone:** that's fast, but with a few hundred frames it forgets RacketVision. Training on both from the base weights keeps both domains; the cost is a few hours on the GPU.
- **Split by frame at random:** neighbouring frames are near-copies, so the test score would be inflated. Split by video.
- **Promote on a combined score:** RacketVision's test set is ~900 rackets and ours will be smaller, so the sum would hide ours. Ours decides, and RacketVision's is reported so a big drop shows.

## Risks and open questions
- **Our test set will be small at first.** With 2–3 test videos the PCK is noisy. The `.json` gives the frame count, and the PR states the uncertainty. Promotion should wait for ~100 test rackets (a setting).
- **Training time:** 8 h on the GTX 1060 for 40 epochs, and the worker can't use the GPU meanwhile. The training command says so, and it refuses to start while a worker job is running.
- **Copyright:** exported frames are broadcast footage and stay in `data/`; the manifest has filenames and counts only.

## Changes made while building it
- **It all lives in `engines/racket/train.py`:** `RacketExport`, `both_yaml()`, `better()` and `promote()` sit next to `RacketTrainer`, which they feed.
- **The new and the current model are both scored on both test sets** at the end of `make train-racket`, so `better()` compares like with like. The current model was never scored on our test set before.
- **`[labelling] min_test_rackets` (100):** below it, RacketVision's test set decides, as the risk above asks.
- **`make dataset-racket` checks the DB is at version 8** itself. The worker's `SCHEMA_VERSION` stays 7, since the worker's jobs don't read labels.
- **Training refuses to start while a worker job is running** (`JobRepo.running()`).

## Acceptance criteria
- [x] `tests/test_racket_dataset.py` (new, synthetic clip, temp DB, in CI's engine job):
  - two videos' labels export to YOLO files with the right normalised numbers;
  - a null point writes `0 0 0`; a `done []` frame writes an empty label file; a skipped frame writes nothing;
  - a video's frames all land in one split, and the split doesn't change when more labels are added;
  - the manifest's counts match.
- [x] `better()` and `promote()`: the better model is kept, the worse one is reported and dropped, `.prev.pt` is written. Tested with fake metrics.
- [x] A real run once the owner has 300+ labelled frames (451, Kaggle run 1, promoted 2026-12-21): RacketVision test PCK 0.658 → 0.682, box recall 0.922 → 0.907; our validation (19 rackets) 0.086 → 0.290. Our own test split stays sealed until the split is frozen ([TLD-0037](0037-evaluation-integrity.md)); `make final-racket` scores it then. See [results](../results.md).

## Rollout and rollback
`make dataset-racket`, then `make train-racket`. Promotion replaces the weights; `.prev.pt` is the rollback (copy it back). A Ball and racket re-run brings the model to a video.

## Tasks
- [x] `RacketExport` and `make dataset-racket`, with tests
- [x] training on both sets, both test sets scored, `promote()`, the `.json`, with tests
- [x] docs: mlops.md, architecture, README

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Export, split, manifest | `mlops`, `db-manager` | inline, `own-racket-dataset` |
| Training, evaluation, promotion | `mlops` | inline, `own-racket-dataset` |
