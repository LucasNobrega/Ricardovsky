# MLOps: models, data, training, delivery

How the project's models are chosen, fed, trained, judged and shipped. The application itself is in [architecture.md](architecture.md); the plan is in [roadmap.md](roadmap.md). Every result so far is in [results.md](results.md).

## The models

| Task | Model | Weights | Trained by us | Judged by |
|---|---|---|---|---|
| Body pose | YOLO26m-pose (COCO, 17 keypoints) | downloaded by ultralytics | no | id switches, coverage, `make pose` |
| Ball | TrackNetV3, RacketVision's tennis weights | `data/models/racketvision_balltrack.pth`, pinned URL and SHA-256 | not yet: `make train-ball` trains a narrower one with this one as teacher ([TLD-0045](tld/0045-small-ball-net.md)) | `make eval-ball`: F1 on RacketVision's 43 test clips; the ball track's frames, bounces, still stretches |
| Racket | YOLO26s-pose fine-tuned, 5 keypoints (head tip, head base, handle, head sides) | `data/models/racket-yolo26s-pose.pt` + `.json` | yes: `make dataset-racket`, then `make train-racket` (RacketVision + ours) | PCK@0.1 and box recall on validation data for promotion, reserved local test for final reporting |
| Court | none: line fitting (OpenCV) | — | — | keypoint error on sampled frames |
| Strokes | rules (`rules`), rules + ball + racket (`fusion`, TLD-0016), a temporal CNN on the pose (`learned`, TLD-0031), fusion's strokes typed by that CNN (`hybrid`, TLD-0033) | `data/models/strokes-tcn.pt` + `.json` (`learned`) | yes: `make train-strokes`, on the live labels | `make eval-strokes` against the owner's labels, held-out videos for `learned` |

## Evaluation protocol

[Freeze the local dataset](guide.md#freeze-a-dataset) before model selection. Training and validation use separate recording groups. Reserve final evaluation for the chosen model. See [TLD-0037](tld/0037-evaluation-integrity.md) for annotation coverage and group assignment.

## Stroke experiments

[Stroke training](guide.md#stroke-experiments) creates independent candidates, including when training on all videos. Inspect and compare saved runs before explicitly promoting a checkpoint. The worker uses the promoted default for learned or hybrid spotting unless a custom path overrides it. See [TLD-0036](tld/0036-experiment-management.md) for provenance and rollback.

## Racket training loop

```mermaid
flowchart LR
  V[videos in data/] --> L[Training data page<br/>label frames]
  M[current model] -- guesses --> L
  L --> DB[(labels table)]
  DB --> X[make dataset-NAME<br/>export, split by video]
  P[public dataset<br/>e.g. RacketVision] --> T
  X --> T[make train-NAME<br/>GPU, worker venv]
  T --> E[evaluate<br/>public and local validation]
  E -- better on validation --> R[promote:<br/>data/models/NAME.pt + .json]
  E -- worse --> K[keep the current model]
  R --> S[pipeline steps<br/>use it]
  S --> M
```

1. **Label** ([TLD-0026](tld/0026-training-data-page.md)): the Training data page shows frames from the owner's videos and records what is in them. A frame is labelled whole, every racket in it, or skipped. The current model's guess is the starting point, so labelling is mostly correcting.
2. **Export** ([TLD-0027](tld/0027-own-racket-dataset.md)): the labels and the videos become a dataset on disk in the trainer's format, frames decoded by the same OpenCV path the page showed. The split is by video, never by frame: neighbouring frames are near-copies, and a frame-level split would score the model on what it has seen.
3. **Train:** on the public set plus ours, on the GPU, in the worker's environment (`.venv`).
4. **Evaluate:** on the public and local validation sets. Local validation decides once it has at least `min_test_rackets` annotated rackets.
5. **Promote:** the new weights replace the current ones only if they do better on the validation set. The previous weights stay as `NAME.prev.pt`. The `.json` beside the weights records what made them (below).
6. **Use:** the pipeline steps load `data/models/NAME.pt`. A re-run of the step brings the new model to a video.

## What is recorded

Everything a model's numbers depend on sits in its `.json` beside the weights:
- **datasets:** for each, its name, frame and object counts, and a hash of its label files, so two models can be compared only when their evaluation inputs match;
- **code:** the git commit (`git describe --always --dirty`);
- **training:** the base model, image size, epochs, batch and hours;
- **metrics:** per validation set, PCK@0.1 per keypoint, box recall and the frame counts.

Outputs that a step writes (the pose file, the objects file, a stroke set) record their model and parameters in their own `params`, as they do today. So a result can always be traced to the weights and the code behind it.

## Where things live

| What | Where | In git |
|---|---|---|
| videos (copyrighted broadcast footage, the owner's recordings) | `[paths] videos` | never |
| labels | the `labels` table in `data/ricardovsky.db` | never |
| exported datasets, public datasets | `data/datasets/` | never |
| weights and their `.json` | `data/models/` | never |
| stroke runs (manifest, checkpoint, optional event report) | `data/experiments/strokes/<run-id>/` | never |
| racket training runs (curves, checkpoints) | `data/models/<name>-runs/` | never |
| code, TLDs, this file | the repo | yes |

The repo is public and the data isn't. PRs carry numbers and text, never frames.

## CI, CD and continuous training

```mermaid
flowchart LR
  PR[pull request] --> CI
  subgraph CI [GitHub Actions: no GPU, no data]
    E[engine: CPU torch, ruff,<br/>unit tests on synthetic clips]
    A[api: app venv, API and config tests]
    W[web: docker build, health,<br/>pages served]
  end
  CI -- green --> M[merge to main]
  M --> G[publish: image to GHCR]
  M --> D[owner: make deploy<br/>app container + worker]
  subgraph CT [the owner's machine: GPU and data]
    T[make train-NAME, eval-NAME] --> N[numbers in the PR]
  end
  N --> PR
```

- **CI** runs on every PR, in three jobs: `engine`, `api` and `web`. It tests the code that trains, exports and labels on synthetic clips and temporary databases. It never sees a real frame and never trains.
- **CD:** `publish` pushes the app image to GHCR from `main`. Locally, `make deploy` rebuilds and restarts the app; the worker runs from the checkout. Weights are never in the image: the steps load them from `data/models/`.
- **Continuous training (CT) is manual and local:** the owner runs `make train-NAME` when the labels have grown, and the run writes its numbers. A PR that changes a model, or what it's trained on, carries those numbers as its evidence. Promotion is the rule in step 5, not a CI gate, because CI has no GPU and no data.
