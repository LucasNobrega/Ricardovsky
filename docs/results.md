# Model results

Every model result so far, newest first within each model. Each row gives the data the model was scored on, its numbers and what was decided. The design and the full tables are in the linked TLDs. The weights and their `.json` stay in `data/models/` ([MLOps](mlops.md#what-is-recorded)), and a new result adds a row here.

See the [21 December ML review](ml-review-2026-12-21.md) for pooled stroke results, the local racket validation split and the next experiments.

## Optional motion cues

**22 December 2026 · Keep all three cues experimental.** [Reproduction and annotation guide](algorithms/motion-cues.md). Run revision `11392f8`. The comparisons use the offline joint fit as the first pass.

- **Supporting arm (#121).** Djokovic backhand, mask 12–16 inclusive. Frames 12–14 qualified. Median shaft error rose from 4.00° to 7.02°. The dominant pivot never changed. Neither pass had enough consecutive confident wrist pairs to count proximity swaps. On the synthetic aligned control, median shaft error was 0.089° before and 0.094° after with zero swaps. The forehand, serve and explicitly one-handed controls stayed at 0.089° with zero swaps. An isolated crossing caused two nearest-wrist changes in each pass and zero pivot changes.
- **Contact (#122).** The Djokovic replay produced no candidate. No manually verified timing was available. On the synthetic hit, visual timing found the correct frame despite a missing central ball measurement. A synchronised transient 5 ms into that frame reduced the simulated timing discrepancy from 5 ms to zero. The four negative controls produced zero contact proposals across a straight pass, a distant miss, a practice swing with no ball and a marked bounce. An additional vertical reversal without a bounce label was also rejected. These are controlled checks with supplied transient times.
- **Phase prior (#123).** A synthetic training motion per family supplied one reviewed acceleration phase. Separate trajectories used perturbed orientations and noisy anchors around a five-frame gap. The values below are median shaft errors in degrees before and after refinement. View differences are simulated by angular offsets and view tags. A missing family or a reversed trajectory with incompatible anchors suppressed the cue.

| Synthetic family | Same view | Different view |
|---|---|---|
| Backhand | 20.74 → 15.14 | 20.67 → 18.08 |
| Serve | 20.86 → 15.23 | 20.87 → 18.27 |
| Forehand | 20.62 → 15.03 | 20.69 → 18.11 |

No frozen groups or reviewed phase dataset were available locally. Generalisation to unseen players, actual view changes and atypical strokes remains unmeasured. Reserved labels stayed sealed.

## Full-body fit

**22 December 2026 · Better for hidden joints, no gain for the racket. Offline only.** [The model](algorithms/motion-reconstruction.md#full-body-model). The first 700 posed frames of eight recordings, single joints hidden. Errors are in torso lengths against the pose model's own hidden detections, as **straight line / body fit**.

| Hidden | Frames | Joint frames | Median error | 90th percentile |
|---|---:|---:|---|---|
| Arms | 5 | 2,090 | 0.040 / 0.029 | 0.133 / 0.107 |
| Arms | 15 | 3,435 | 0.107 / 0.057 | 0.351 / 0.258 |
| Legs | 5 | 3,465 | 0.029 / 0.023 | 0.086 / 0.074 |
| Legs | 15 | 7,485 | 0.074 / 0.060 | 0.254 / 0.211 |
| Trunk | 5 | 3,440 | 0.027 / 0.018 | 0.080 / 0.056 |
| Trunk | 15 | 7,230 | 0.071 / 0.045 | 0.215 / 0.163 |

- **By recording.** At five frames the mean error is lower or within 0.003 of the line in all eight. The gain is near zero on Nadal and the Federer serves.
- **Racket.** On the Djokovic development clip `body` matches `joint`: median shaft error 13.1° against 13.2° through five hidden frames and 68.6° against 69.7° through 15, at the same coverage. Trunk and legs do not tell where a hidden racket points.
- **Not measured.** Errors against hand-labelled joints, several joints hidden together, and any effect on stroke detection.

## Offline racket reconstruction

**22 December 2026 · Keep `held` in production.** Run revision `170d321` with cache key `7c1eaaa86530` (prefix). [Replay instructions](algorithms/reconstruction-benchmark.md#compare-and-inspect-a-fit). The two experimental fits reduced some long-gap errors on the Djokovic development clip. They also abstained on many more frames. Neither is ready for rollout. The 66-frame clip is training material and some labels originated as suggestions. The 161 overlapping masks are correlated.

Triples are **held / joint / rigid**. Median errors use frame occurrences where all three produced the required measurement. Coverage and visible-point PCK use all eligible targets for each method.

| Gap | Paired tips | Tip error px | Head centre px | Shaft error ° | Coverage % | PCK@0.1 % |
|---|---:|---|---|---|---|---|
| Natural | 14 | 26.8 / 37.2 / 42.7 | 13.3 / 28.1 / 24.6 | 10.2 / 7.0 / 11.5 | 77.8 / 77.8 / 77.8 | 37.3 / 28.9 / 19.3 |
| 3 | 99 | 24.1 / 26.7 / 26.8 | 14.7 / 20.3 / 22.6 | 9.4 / 6.8 / 10.7 | 90.7 / 76.7 / 76.7 | 41.7 / 34.6 / 20.8 |
| 5 | 145 | 50.1 / 46.4 / 50.6 | 34.1 / 36.5 / 38.3 | 17.0 / 13.2 / 16.5 | 90.1 / 71.8 / 71.8 | 28.0 / 19.1 / 12.2 |
| 10 | 184 | 162.0 / 154.9 / 146.8 | 119.7 / 106.8 / 106.8 | 79.8 / 71.0 / 72.4 | 81.6 / 58.3 / 58.3 | 5.4 / 3.8 / 2.9 |
| 15 | 195 | 194.9 / 159.2 / 167.7 | 146.7 / 115.8 / 124.9 | 100.5 / 69.7 / 83.2 | 90.4 / 55.1 / 55.1 | 3.7 / 3.9 / 2.8 |

- **Reliable observations.** All methods kept the 25 already accurate unmasked tips inside tolerance. Median changes were 0 / 0.17 / 2.69 px. The shared shape reduced 10-frame tip error but moved clean points more and degraded PCK. Keep the shape optional.
- **Recovery.** At 3, 5, 10 and 15 frames all three methods recovered on 45/54, 41/47, 31/35 and 24/25 trials. Median delay among recoveries was 0, 0, 0 and 1 frame. No manual contact timing was available for this clip.
- **Uncertainty.** In five-frame masks the joint fit had median tip errors of 38.2 px for scores from 5 to under 15 px (112 occurrences) and 198.0 px at 15 px or more (33). The indicator substantially understates error. Suppress unsupported speeds and contacts.
- **Cost.** Across the masked runs the three methods took about 11 / 54 / 86 seconds respectively on the development host, including shared initialisation in each method. The process peaked near 1.1 GiB RSS including detection. Summing method times double-counts shared work.
- **Player continuity.** On `Murray-forehand-slowmotion.mp4`, one pose detection pass at stride 1 fed the same near-player stitcher with and without the four saved picks. Automatic selection covered 1,880 of 2,169 frames and the picks covered 1,788. There were 54 different track IDs on mutually covered frames, including 36 in frames 871–1357, and 92 frames with only an automatic selection. The automatic run had five switches and the picked run had three. These disagreements need review. Verified wrong-player counts remain unknown. Reserved labels stayed sealed.

**Validation gate.** The existing PCK tolerance is 10% of the longer labelled box side. Use independent practice and match sessions from [#53](https://github.com/LucasNobrega/Ricardovsky/issues/53) before any release decision. None were available for this run. Proposed gates pending agreement are lower paired tip and centre errors, no regression in coverage or clean-tip accuracy, no additional false positives or wrong-player frames and at most twice the tracker time. Review by player, camera and gap length. Keep the reserved test sealed until the gates are agreed.

## Racket keypoints (YOLO26s-pose, 5 points)

Scored with PCK@0.1, the share of keypoints within 0.1 of the racket box's longer side, and with box recall, the share of labelled rackets found. Validation decides promotion, and test is reported once per promoted model.

| Date | Model | Trained on | Scored on | PCK@0.1 | Box recall | Weakest keypoint | Decision |
|---|---|---|---|---|---|---|---|
| 2026-12-23 | Kaggle run 3 (21 December, evening): 83 epochs on a T4 in 5.7 h, best epoch 68, batch 16, imgsz 960 | RacketVision + 774 of our frames | Our val (135 rackets) | **0.822** | **0.904** | left 0.714 | **promoted**: beats 0.816 and 0.770 |
| | | | RacketVision val (767) | **0.712** | **0.923** | handle 0.487 | |
| | | | RacketVision test (892) | 0.655 | 0.883 | handle 0.414 | test, after promotion: below run 1's 0.682 |
| 2026-12-23 | Kaggle run 4: 61 epochs on a T4 in 4.7 h, best epoch 46, batch 16, imgsz 960 | RacketVision + 1,147 of our frames | Our val (135) | 0.816 | 0.881 | left 0.722 | beat run 1, then lost to run 3 by 3 keypoints of 662 |
| | | | RacketVision val (767) | 0.693 | 0.919 | handle 0.456 | |
| | | | RacketVision test (892) | 0.669 | 0.918 | handle 0.428 | test, scored for the comparison below |
| 2026-12-23 | Kaggle run 1, re-scored as the baseline | | Our val (135) | 0.770 | 0.830 | right 0.656 | replaced |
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

What runs 3 and 4 say:
- **Our labels help on our videos:** 0.770 to 0.822, and 9 of 16 small rackets found instead of 2.
- **They cost a little on broadcast footage:** 0.682 to 0.655 on RacketVision's test set, which does not decide the promotion.
- **373 more labelled frames gave no measurable gain** (runs 3 and 4 are level on our validation set). It is one run each.

### Run 3 (installed) against run 4 (the candidate), 2026-12-23

**The data can't tell them apart, so run 3 stays.** Differences are run 4 minus run 3. The range (95%) comes from resampling whole moments of our videos (frames under 0.5 s apart count as one) or whole RacketVision clips, 20,000 times. Through a tracker, found means shown, and the practice video was scored on clips of a second each side of its labels.

| Scored on | Run 1 | Run 3 | Run 4 | PCK difference | Rackets found |
|---|---|---|---|---|---|
| Our val: 135 rackets, 25 moments, 2 videos | 0.770 | 0.822 | 0.816 | -0.006 (-0.071 to +0.041) | -0.022 (-0.090 to +0.008) |
| RacketVision val: 767 rackets, 35 clips | 0.707 | 0.712 | 0.693 | -0.018 (-0.035 to -0.001) | -0.004 (-0.021 to +0.014) |
| RacketVision test: 892 rackets, 43 clips | 0.682 | 0.655 | 0.669 | +0.014 (-0.019 to +0.061) | +0.035 (-0.002 to +0.087) |
| Our val through the app's default tracker (`measured`), near player, 114 rackets | 0.893 | 0.891 | 0.904 | +0.013 (-0.021 to +0.059) | +0.009 (0 to +0.050) |
| Our val through `held` (`motion` pipeline), near player, 116 rackets | 0.854 | 0.847 | 0.873 | +0.026 (-0.014 to +0.095) | 0 |

- **By video:** the Ferrer backhand 0.963 against 0.951 (87 rackets), the Alcaraz and Ruud practice 0.564 against 0.568 (48).
- **By size** (longer side): under 64 px 0.412 against 0.325 (16 rackets), 64 to 128 px 0.642 against 0.733 (26), larger 0.939 against 0.922 (93).
- **By keypoint:** run 4 is lower on the top (-0.045), bottom (-0.023) and handle (-0.060), level on the left (+0.008) and higher on the right (+0.092). The top's range alone leaves out zero, one of many looked at.
- **One shot carries run 4's gains.** Run 4 gains 13 keypoints on 19 frames in a row (0.3 s) of one player walking, where run 3 misplaces the right side of the head, and loses 17 on all the rest. Without that shot, a check made after seeing the result, run 4 is behind on our val by 0.030 (0.007 to 0.086) and level through both trackers (-0.004 and -0.002).

How far to trust our validation set:
- **It only shows large differences:** about 0.08 or more, 4 times in 5. With separate moments from more videos, if they vary as these do, about 150 would show a difference of 0.03 and 330 one of 0.02. Today's 0.006 would need about 3,600, which isn't worth labelling.
- **The PCK reads high.** 62 of its 123 frames with a racket repeat the label before, because the player stands still. 56 of those are easy Ferrer frames where every model scores 1. On the other 73 rackets the three score 0.582, 0.690 and 0.673.
- **False boxes can't be counted.** 51 frames are labelled as having no racket, and run 3 puts a box on 45 of them, run 4 on 44. In at least 41 the player walks with the racket in plain view, so the label is missing. PCK isn't affected.
- **Training has the same fault.** 154 of run 4's training frames have an empty label. Run 1 is at least 0.5 sure of a racket in 22 of them, and by eye at least 14 of those show one. Whether that held run 4 back wasn't tested.
- **Neither score is fully independent.** Both runs picked their best epoch on validation: run 3 with 30 of these 174 frames, run 4 with all of them.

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

### What a stroke's confidence says, 5 folds by video (2026-12-23)

The confidence did rank right above wrong, but it read too high. It was the net's mean probability of a stroke, of any type. **Now it is the mean probability of the type it names.** The strokes found are the same.

27 labelled videos, 1,886 strokes, the one with the blank pose left out. Each video is scored by a net that never saw it (3,000 steps, seed 0). "Right" is a matched stroke with the right type.

| Confidence | Detections before | Real stroke | Right | Detections now | Real stroke | Right |
|---|---:|---:|---:|---:|---:|---:|
| 0.9 to 1 | 1,262 | 91% | 89% | 1,004 | 92% | 91% |
| 0.8 to 0.9 | 448 | 76% | 68% | 450 | 84% | 79% |
| 0.7 to 0.8 | 204 | 47% | 37% | 192 | 67% | 56% |
| 0.6 to 0.7 | 126 | 25% | 11% | 165 | 50% | 42% |
| 0.5 to 0.6 | 41 | 15% | 5% | 127 | 43% | 29% |
| under 0.5 | 0 | | | 143 | 38% | 20% |

AUC is the chance that a right detection scores above a wrong one (0.5 is a coin toss).

| Score | Right or not | Real stroke or not | Right type, among real |
|---|---:|---:|---:|
| before: probability of a stroke | 0.803 | **0.789** | 0.798 |
| **now: probability of the type** | **0.814** | 0.776 | **0.871** |
| the hybrid's weighted sum (`candidate_fusion`) | 0.805 | 0.781 | 0.833 |
| its parts: strongest frame | 0.778 | 0.767 | 0.765 |
| type's share of the stroke votes | 0.747 | 0.699 | 0.846 |
| wrist speed | 0.732 | 0.736 | 0.674 |
| ball at the racket | 0.511 | 0.509 | 0.514 |
| joints seen | 0.383 | 0.411 | 0.316 |

- **Sure gains.** The squared error against right or wrong falls from 0.181 to 0.154, and the type AUC rises by 0.07. Both hold when the videos are resampled (95%: 0.016 to 0.038, and 0.013 to 0.168). The two other AUC changes are within noise.
- **A second round** (other folds, seed 1) agrees: squared error 0.198 to 0.167, type AUC 0.764 to 0.883, right or not 0.790 to 0.805. Telling a real stroke from none falls a little in both rounds (0.780 to 0.758 here), within noise each time.
- **Unlabelled footage.** A detection more than 2 s before the first label or after the last is unknown and left out (65 of 2,146). Between them, a detection without a label counts as wrong. Some are real strokes nobody labelled, so every share is a lower bound.
- **Tried, not kept.** A logistic fit, checked on folds it never saw, brings the squared error to 0.141 on this score and to 0.126 on all the parts together. It would also learn the missing labels as mistakes, and it is tied to one trained net. Worth another look once whole videos are reviewed.

### Strokes filmed from the front, 2 sets of 5 folds by video (2026-12-23)

27 labelled videos, 1,886 strokes, each video scored by a net that never saw it (3,000 steps, no other option). `--turn` is off by default.

| Folds | Training | Found | Right type too | False | Time and type F1 |
|---|---|---:|---:|---:|---:|
| seed 0 | as before | 1,650 | 1,541 | 442 | 0.775 |
| seed 0 | **`--turn`** | 1,653 | 1,558 | 435 | **0.784** |
| seed 1 | as before | 1,658 | 1,552 | 525 | 0.763 |
| seed 1 | **`--turn`** | 1,687 | 1,580 | 499 | **0.776** |

- **Why.** On a slow-motion backhand compilation filmed across the net, nets that never saw it got the type right on 6 of 70 strokes. From the front, a right-hander's backhand moves across the picture like a left-hander's forehand from behind. With `--turn`: 25 and 22 of 70.
- **The gain is small and not certain.** With the videos resampled, the F1 change is -0.012 to +0.031 on seed 0 and -0.004 to +0.029 on seed 1. Without that compilation it is about level on seed 0 and slightly better on seed 1.
- **Tried, not kept.** Half the training crops turned at random, whatever the view: 8 more right, 23 more false, F1 0.771 on seed 0.
- **Tried, not kept: splitting merged strokes.** On the 12 videos run on 23 December, 43 of the 76 missed strokes sit under one detection that covers two or more, 33 of them in three slow-motion videos. Splitting at a dip in the net's probability found about 20 more and added 60 to 75 false ones. Splitting only unusually long detections was level at best, and splitting at cuts slightly worse.

### The network decides what is a stroke, 4 folds by video (2026-12-22)

All 27 labelled videos, 2,090 strokes. Each video is scored by a net that never saw it (3,000 steps, seed 0, no optional features). No two videos were found to share footage at the same speed. The decoding settings were chosen on three folds and scored on the fourth. Every fold chose the same ones.

| Spotter | Recall | Precision | Right type among found | Time and type F1 |
|---|---:|---:|---:|---:|
| rules | 53.3% | 64.4% | 63.1% | 0.368 |
| fusion (the default before) | 53.3% | 64.3% | 63.0% | 0.367 |
| learned, as before | 75.1% | 72.0% | 91.7% | 0.674 |
| learned + rule proposals (`candidate_fusion`, `decode_v2`) | 79.7% | 61.6% | 90.2% | 0.626 |
| **learned, `min_run_s` 0.5 and `core_contact`** (the default now) | **76.0%** | **77.1%** | **92.4%** | **0.708** |

- **Why the rules missed 976.** A fixed minimum wrist travel rejected most of them. Another 217 are one video (Djokovic and Kecmanović) whose pose file is blank: the click on the player landed 25 px beside their box. Without that video, recall is 84.8%.
- **Precision is a lower bound.** In a sample of 16 predictions with no label nearby, about 10 showed a real, unlabelled stroke.
- **Tried, not kept.** Joining neighbouring runs lost real back-to-back strokes. The `robust`, `bio` and `augment` features, and averaging two nets, changed time and type F1 by about 0.02 or less.
- **Contacts.** 31 of the 33 timed contacts are matched within 150 ms. They come from two videos.

### Cross-validation, 4 folds by video (2026-12-21)

All 16 labelled videos (1,181 live intervals and 33 timed contacts). Each video is scored by a net that never saw it. The net uses speed training and no cues.

| Spotter | Live detection F1 | Type right on live matches | Contact F1, 2 videos | Timed joint F1 |
|---|---|---|---|---|
| fusion (default then) | 0.66 | 410 of 817 (50%) | **0.83** | 0.77 |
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
| 2026-12-23 | Every second frame of a 60 fps video measured, the rest estimated: pose, ball, racket | 156 to 89 ms per frame, all steps. Estimated ball F1 0.881 against 0.928 measured | [TLD-0040](tld/0040-every-second-frame.md) |
| 2026-12-23 | Follow one near player per shot instead of the largest person of each frame | Frames on the wrong person: Fonseca 2,128 to 0, Ferrer 69 to 0, Ruud 76 to 45 | [TLD-0042](tld/0042-follow-one-player.md) |

## Ball

| Date | What | Result | Source |
|---|---|---|---|
| — | TrackNetV3 with RacketVision's tennis weights, frame alignment check | F1 0.918, or 0.597 shifted by one frame | [TLD-0011](tld/0011-ball-and-racket-tracking.md) |
| 2026-12-23 | The same network with `make eval-ball`, on 2 in 3 of the labels of the 43 test clips | F1 0.900 (precision 0.938, recall 0.864); 0.927 on the 16 clips of TLD-0040, 0.928 there | [TLD-0045](tld/0045-small-ball-net.md) |
