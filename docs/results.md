# Model results

Every model result so far, newest first within each model. Each row gives the data the model was scored on, its numbers and what was decided. The design and the full tables are in the linked TLDs. The weights and their `.json` stay in `data/models/` ([MLOps](mlops.md#what-is-recorded)), and a new result adds a row here.

See the [21 December ML review](ml-review-2026-12-21.md) for pooled stroke results, the local racket validation split and the next experiments.

## Racket keypoints (YOLO26s-pose, 5 points)

Scored with PCK@0.1, the share of keypoints within 0.1 of the racket box's longer side, and with box recall, the share of labelled rackets found. Validation decides promotion, and test is reported once per promoted model.

| Date | Model | Trained on | Scored on | PCK@0.1 | Box recall | Weakest keypoint | Decision |
|---|---|---|---|---|---|---|---|
| 2026-12-21 | Kaggle run 2: 106 epochs on a T4 in 6.9 h, batch 16, imgsz 960. Meant for the new labels, but Kaggle mounted the old dataset version | RacketVision + the same 377 frames as run 1 | RacketVision val (767) | 0.702 | 0.922 | handle 0.494 | kept run 1: 0.702 < 0.707 |
| | | | Our val (19) | 0.269 | 0.316 | | |
| 2026-12-21 | Kaggle run 1: 126 epochs on a T4 in 8.4 h, best epoch 112, batch 16, imgsz 960 | RacketVision + our 377 frames (310 rackets) | RacketVision test (892 rackets) | **0.682** | 0.907 | handle 0.511 | test, after promotion |
| | | | RacketVision val (767 rackets) | **0.707** | **0.922** | handle 0.494 | **promoted**: beats 0.678 |
| | | | Our val (19 rackets) | **0.290** | **0.368** | left 0.158 | |
| 2026-12-21 | Local model from 2026-12-20, re-scored as the baseline | | RacketVision val (767) | 0.678 | 0.905 | handle 0.429 | replaced, kept as `.prev.pt` |
| | | | Our val (19) | 0.086 | 0.105 | | |
| 2026-12-20 | Local: 40 epochs at most in 8 h, batch 8, imgsz 960 | RacketVision + our first labels | RacketVision test (892 rackets) | 0.658 | 0.922 | handle 0.412 | promoted ([TLD-0027](tld/0027-own-racket-dataset.md)) |

The same runs measured by ultralytics on its validation set, as box mAP50 / mAP50-95 and pose mAP50 / mAP50-95:
- **Kaggle run 1** (698 images: RacketVision plus 11 of ours): box 0.905 / 0.517, pose 0.912 / 0.687.
- **2026-12-20 local** (687 RacketVision images): box 0.893 / 0.490, pose 0.897 / 0.660.

Our 555 training frames (586 rackets) haven't been trained on yet: run 2 read the old dataset version.

### Near-racket coverage on our clips (2026-12-21)

17 posed videos, 120 frames sampled from each where the near player's wrist is seen. Coverage is the share of those frames where the wrist selector finds a racket, before the tracker fills any gaps.

| Model | Mean | Lowest | Highest |
|---|---|---|---|
| 2026-12-20 local | 0.39 | 0.10 (the Roddick serves) | 0.57 |
| **Kaggle run 1** | **0.66** | 0.42 (Ferrer, the Nadal slice drills) | 0.84 |

Our racket labels come from these videos, so the gain is partly measured on frames the model trained on.

### Racket tracking ([TLD-0028](tld/0028-racket-tracking.md), 2026-12-20)

On RacketVision's 43 test clips (199 frames where the near player holds the racket):

| Tracker | Racket shown | PCK | Head points |
|---|---|---|---|
| `none` (per-frame choice) | 85% | 0.646 | 0.692 |
| **`held`** (the default) | 94% | **0.685** | **0.733** |
| `interp` | 94% | 0.676 | 0.725 |

## Strokes

**F1** for finding strokes counts a stroke as found when the prediction overlaps the label, or for a contact label, when it's within ±0.15 s of it. **Type** is the share of matched strokes given the right type.

### Cross-validation, 4 folds by video (2026-12-21)

All 16 labelled videos (1,181 live intervals and 33 timed contacts). Each video is scored by a net that never saw it. The net uses speed training and no cues.

| Spotter | Live detection F1 | Type right on live matches | Contact F1, 2 videos | Timed joint F1 |
|---|---|---|---|---|
| fusion (default) | 0.66 | 410 of 817 (50%) | **0.83** | 0.77 |
| hybrid | 0.66 | 624 of 817 (76%) | **0.83** | **0.83** |
| learned | **0.68** | **708 of 895 (79%)** | 0.77 | 0.77 |

Two forehand compilations stand out. Camera angle is a possible explanation. The 2024 forehand compilation gets 0 of 77 types right with hybrid, and the 2021 one gets 28 of 78.

### Stroke net trained on all labels (2026-12-20, `make experiments`)

| Experiment | Train / test videos | Test per-frame accuracy | Same pair with the earlier net |
|---|---|---|---|
| `20261220T141152Z-730bfd8b` (pair A held out: Indian Wells and the serve compilation) | 14 / 2 | 0.732 | 0.727 |
| `20261220T141344Z-1cd12f04` (pair B held out: Ferrer and the ATP backhand compilation) | 14 / 2 | **0.821** | 0.696 |
| `20261220T140916Z-15e9f34e` (all labels, the candidate to promote) | 16 / 0 | — | — |

| Held out | Spotter | Contacts (F1) | Finds strokes (F1) | Type right |
|---|---|---|---|---|
| A | learned | 0.80 | 0.57 | 39 of 40 |
| A | hybrid | **0.91** | — | 37 of 37 |
| A | fusion | — | — | 19 of 37 |
| B | learned | — | **0.84** | 180 of 184 |
| B | hybrid | — | 0.81 | 156 of 159 |
| B | fusion | — | — | 89 of 159 |

### Earlier stroke results

| Date | What | Result | Decision |
|---|---|---|---|
| 2026-12-20 | Fusion's cues as net inputs ([TLD-0033](tld/0033-hybrid-stroke-spotter.md) step 2) | Indian Wells contacts 0.79 with cues against 0.86 without | `--cues` kept as an option, off by default |
| 2026-12-20 | Speed training, `--speed 8` against `--speed 1` ([TLD-0033](tld/0033-hybrid-stroke-spotter.md)) | Indian Wells learned F1 0.74 against 0.60. Later pairs: A contacts 0.86 against 0.67, B 0.79 against 0.81 | on by default |
| 2026-12-20 | Hybrid ([TLD-0033](tld/0033-hybrid-stroke-spotter.md) step 1) | Ferrer: finds 0.88, type 96%, right time and type ≈ 0.84. Indian Wells: 0.91, 15 of 15 | meets both criteria |
| 2026-12-20 | Learned, first runs ([TLD-0031](tld/0031-learned-stroke-spotter.md)) | Ferrer 0.72 (type 96%), Indian Wells 0.69, train accuracy 1.00 | off: fusion finds more |
| earlier | Fusion ([TLD-0016](tld/0016-strokes-v2-fusion.md)) | contact error 46 ms, macro-F1 0.96 for types | the default |

## Pose

| Date | What | Result | Source |
|---|---|---|---|
| 2026-12-20 | Pose on 1 frame in k at 60 fps (`[pose] max_fps = 30`) | 2.5× faster (353 s → 143 s). Joint error median 0.002 torso lengths, p95 0.009. Hybrid's strokes the same | [TLD-0034](tld/0034-pose-stride.md) |
| 2026-12-20 | Who is who across changeovers, simulated on Ferrer | 0 of 24,716 frames on the wrong person | [TLD-0035](tld/0035-one-person-across-changeovers.md) |

## Ball

| Date | What | Result | Source |
|---|---|---|---|
| — | TrackNetV3 with RacketVision's tennis weights, frame alignment check | F1 0.918, or 0.597 shifted by one frame | [TLD-0011](tld/0011-ball-and-racket-tracking.md) |
