# Phase 10 · Stroke experiments

All switches start off. Existing fusion, learned and hybrid models remain the baselines. The [December review](ml-review-2026-12-21.md) measured 0.548 pooled joint F1 for learned on legacy folds. Establish a new baseline on [frozen, reviewed recordings](guide.md#freeze-a-dataset) before comparing changes. Include reviewed stretches without strokes. Keep the final test sealed.

## 1 · Reuse the same weights

Run these on a machine scheduled for evaluation. Learned and hybrid need a matching checkpoint for the frozen split. Check that the report names the expected spotter and parameters. Hybrid falls back to rules without weights in exploratory mode.

```sh
make eval-strokes ARGS="--spotter hybrid --out hybrid.md"
RICARDOVSKY_STROKES_CANDIDATE_FUSION=true make eval-strokes ARGS="--spotter hybrid --out merged.md"
RICARDOVSKY_STROKES_DECODE_V2=true make eval-strokes ARGS="--spotter learned --out decoded.md"
RICARDOVSKY_STROKES_VALID_CONTACTS=true make eval-strokes ARGS="--spotter fusion --out contacts.md"
```

These settings also work in [the example configuration](../ricardovsky.example.toml). Keep the baseline settings identical between runs. Environment variables override the algorithm-specific tables.

| Ticket | Training command option | Effect during evaluation |
|---|---|---|
| P0.2 | `--decode-v2` | Learned proposals use a lower continuation threshold, bridge up to two missing ticks and split at valleys between local peaks. Class votes weight confident stroke frames. Identity switches and available camera cuts delimit runs. |
| P0.3 | `--valid-contacts` | Reject implausible turns and out-of-reach intersections before ranking. Trim at most one outlier per flight. Penalize residuals and low ball confidence. Prefer observed racket heads, then wrists. |
| P0.6 | `--candidate-fusion` | Hybrid merges rule and learned proposals near the same time. It ranks by class and stroke evidence, visible joints, motion and ball support, rewards agreement and prefers a supported ball contact. Its score is a heuristic. |

New object files include court cuts. Older files still work with identity boundaries. The rule-based timing fallback remains available when a track is missing. These options change inference independently of the network. After promotion configure the desired decoder explicitly.

## 2 · Compare training experiments

Change one factor at a time. Repeat comparisons with the same seeds, held groups, speed range and training budget. Compare across seeds before combining successful options.

```sh
make experiment-strokes ARGS="--seed 7"
make experiment-strokes ARGS="--seed 7 --robust"
make experiment-strokes ARGS="--seed 7 --bio"
make experiment-strokes ARGS="--seed 7 --view"
```

| Ticket | Option | Hypothesis |
|---|---|---|
| P0.1 | `--robust` | Interpolate gaps of at most three ticks at 25 Hz, smooth scale, estimate hip center from shoulders when possible and expose visibility and anchor quality. |
| P0.4 | `--bio` | Projected shoulder and hip directions, separation, elbow and knee angles, wrist reach, spacing, velocity and acceleration help distinguish strokes. These are image-plane proxies. |
| P0.5 | `--view`, `--augment` | Test shoulder-relative wrist coordinates and available camera metadata separately from random joint dropout and camera roll. Viewpoint falls back to the camera field when unavailable. |
| P0.5 | `--turn` | A player who faces the camera is turned around (the picture's left and right swapped, the joints kept), so every stroke reads as filmed from behind. The view comes from the shoulders and hips over 8 s, not from metadata. Better on two sets of folds: [results](results.md#strokes-filmed-from-the-front-2-sets-of-5-folds-by-video-2026-12-23). |
| P1.1 | `--multitask` | Separate detection, conditional type and contact outputs. Only timed strokes supply positive and negative contact ticks. With no timed training examples the neural contact fallback stays disabled. |
| P1.2 | `--hard-negatives` | Add loss on the hardest tenth of reviewed background ticks in each batch. Inspect practice swings and ball bounces for label errors. |
| P1.3 | `--calibrate VIDEO` | Reserve the entire connected training group containing VIDEO for temperature scaling. Keep at least one independent training group. Include background and strokes in calibration. Evaluate the resulting frame probabilities on validation. |
| P1.4 | `--racket` | Add wrist-relative head displacement, visibility and motion. Missing measurements have zero support. |
| P1.5 | `--prioritize` | Write up to 100 uncertain or disputed timestamps to the run's private `review.json`. Inspect these against the video before changing manual labels. |
| P2.1 | `--graph` | Learn a spatial convolution over adjacent COCO joints before temporal processing. |
| P2.2 | `--pretrain 500` | Initialize the encoder by reconstructing masked joints for 500 steps on training crops. Labels are unused in reconstruction. |
| P2.3 | `--multiscale` | Mix parallel short and dilated temporal convolutions at each residual block. |

Multi-task learning, mining, calibration and prioritization require frozen coverage. Calibration clips are excluded from optimization, pretraining and the review queue. Fitting temperature on a group changes the optimization set. Compare `validation_nll_before` and `validation_nll_after` inside `calibration_fit` for the same trained weights. NLL on the fitting group alone cannot demonstrate generalization.

## 3 · Read the results

Under `data/experiments/strokes/<run-id>/`, inspect `manifest.json`, `report.md` and the isolated checkpoint. Each method in `events` has pooled, `views` and `videos` diagnostics. Compare joint F1, detection F1, the forehand confusion row and column, false positives per reviewed minute, and inference seconds on the same hardware. Inference includes court filtering and excludes file reads. Median timing error is conditional on matched timed contacts within 150 ms. Report the number matched alongside it. For validated ball contacts, `median_candidate_spread_s` summarizes the range of physically plausible candidate times. A single plausible candidate gives zero spread even if it is wrong.

Investigate regressions on the two forehand compilations and the Djokovic backhand clip if eligible for validation. Verify player selection, handedness, duplicate source footage and viewpoint before attributing errors. Inspect misses and false clips on unseen phone recordings. Proposed initial goals are 0.75 detection F1, 0.85 matched type accuracy, 0.65 joint F1 and median matched timing error at most 100 ms. Establish the false-positive baseline first. These goals are unverified. No experiment automatically promotes weights.
