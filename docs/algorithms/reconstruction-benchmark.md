# Can we recover the racket through a missed swing?

The offline [motion reconstruction](motion-reconstruction.md) benchmark runs raw selection, `none`, `interp` and `held`. With `--compare` it also runs `joint`, `rigid` and `body` on the same masked input. Production tracking is unchanged.

## Run a replay

Run Body pose first. Use a training or validation recording with reviewed racket frames and a known dominant hand. The worker checks the frozen split when available and otherwise uses the library's racket split. It checks eligibility before reading labels.

```sh
video=Novak-Djokovic_Indian-Wells_2013_backhand_cut.mp4
make benchmark-racket VIDEO="$video"
make benchmark-racket VIDEO="$video" ARGS="--trial 12-17"
```

The second command hides frames 12 through 16. Use `--hand right` or `--hand left` to override the profile, and `--cache-only` to stop after detection. Full runs replay every eligible window that contains at least one reviewed frame. Runtime grows with both clip length and window count.

The command prints the output path under `data/eval/reconstruction/<fingerprint>/`.

- `manifest.json` identifies the inputs and settings. `observations.json` contains source-frame pose and candidate measurements before wrist attachment. Labels remain in the database.
- `report.md` summarises the results. `report.json` includes per-trial counts, target indices, settings and half-open frame IDs. A single replay writes separate `trial-*.md` and `trial-*.json` files. Match the cache key and tracker settings when reproducing a run.
- `arm.json` uses the smoothed body pose and unmasked raw racket selection. This diagnostic never feeds masked trials. Columns follow upper arm, forearm and wrist-to-tip order. The first angle is absolute and the next two are relative turns, clockwise positive. Shape uses wrist-to-tip length units. Missing values are null. Rates use video seconds derived from frame number and FPS. Slow-motion footage needs a verified capture factor to infer real speeds ([#69](https://github.com/LucasNobrega/Ricardovsky/issues/69)).

## Compare and inspect a fit

```sh
video=Novak-Djokovic_Indian-Wells_2013_backhand_cut.mp4
make benchmark-racket VIDEO="$video" ARGS="--compare"
make benchmark-racket VIDEO="$video" ARGS="--compare --trial 12-17"
```

Open `comparison/report.html` to inspect the unmasked fit, or `comparison/trial-12-17.html` to inspect the gap. Step with ← and →, drag the slider or switch methods. The diagram uses source coordinates on a shared scale. Hollow circles are the selected observations. The filled dots show each estimate. The pivot stays on the fitted wrist. The butt is a separate measurement. Grey rows mean the estimate is unavailable. No video, manual labels or network requests are needed to open the file.

The [joint solver](../../src/ricardovsky/engines/racket/joint.py) fits each continuous shot independently. It splits at player changes and gaps in wrist support. It emits estimates only between supported directions, including the anchors. A lone wrist gives no direction. The masked `held` fit and smoothed arm initialise the state. Reprojection uses raw body measurements once, plus selected racket measurements with confidence at least 0.3. The soft L1 loss acts on residuals scaled by confidence squared, changes in projected length and changes in velocity at the source timestamps. A sparse Jacobian differentiates the three rotations about their pivots. Failure stops the run before replacing a report.

- `joint` fits the three body joints and tip. The other points follow the local coordinates of the seeded racket.
- `rigid` also fits the other four points. The median base and butt positions along the shaft define one template per segment. Apparent length and width vary per frame. The solver aligns swapped sides before fitting. A projected width below two pixels leaves the side orientation unavailable.
- A change over 2 px is marked corrected. A gap up to 0.3 video seconds from the nearest observation is marked filled. Beyond that it is projected. The uncertainty indicator adds 2 px divided by confidence, 100 px per second of distance to support, and the observed correction. It is a heuristic for triage. Accuracy requires reviewed targets.

The JSON includes per-method results and a paired section. For each metric the paired subset requires all four methods. Always check coverage and PCK as well. Recovery counts video frames from the end of a mask to the next visible labelled tip within PCK tolerance in the same segment. Attempts without a qualifying frame remain in the denominator. Contact offsets use manual strokes only and measure absolute time between labelled contact and peak projected tip speed within that stroke, timed at the end of each frame interval. This is a timing proxy. The replay does not estimate impact from the ball. Add `--identity-file reviews.json` to compare independent frame-to-person reviews such as `{"40": 0, "87": 1}` against a pose file with person segments. Unverified identity and unsupported contact metrics are null. Process peak RSS includes preparation and all methods. Solver times include masked selection and held initialisation.

See [results and rollout criteria](../results.md#offline-racket-reconstruction).

## Hide body joints

```sh
make benchmark-body VIDEO=Goffin-training.mp4
```

This hides single joints for 3, 5, 10 and 15 posed frames and compares the [full-body fit](motion-reconstruction.md#full-body-model) with a straight line in time. The reference is the pose model's own detection in the hidden frames, so it measures agreement with the detector. It needs a pose file only, no labels and no GPU. `ARGS="--frames 300"` reads a shorter stretch.

## First development baseline

On the Djokovic clip, raw selection found 27 of 45 targets. Both trackers recovered 14 of the 18 natural misses. On those misses the median tip error was 26.8 px for `held` and 75.1 px for `interp`. Across the 21 reviewed empty frames, `held` predicted twice and `interp` never did. Check those frames for occlusion before interpreting the predictions as physical false positives.

Across 161 isolated masks, `held` often produced a racket even when the tip was far from its label.

| Hidden frames | Found / target occurrences | Visible PCK@0.1 | Median tip error | Median shaft error |
|---|---|---|---|---|
| 3 | 117 / 129 | 41.7% | 29.5 px | 9.7° |
| 5 | 182 / 202 | 28.0% | 53.4 px | 16.9° |
| 10 | 266 / 326 | 5.4% | 155.1 px | 76.6° |
| 15 | 320 / 354 | 3.7% | 208.9 px | 110.0° |

Overlapping trials count repeated frames. PCK counts missing predictions as failures within a tolerance of 10% of the longer box side. Medians require paired measurements. In multi-racket frames the nearest labelled butt to the dominant wrist selects the target. Inspect these assignments before drawing conclusions. This clip is training material and some labels came from suggestions.

## Check player continuity without labels

For the Murray regression use one detection pass so both runs see exactly the same people and track IDs. The following reads the saved picks only and leaves the pose file untouched. It uses the near track without a court, as in the development run. A track ID disagreement requires review before calling it a wrong person.

```sh
.venv/bin/python - <<'PYTHON'
from ricardovsky.app import App

app = App.get()
name = "Murray-forehand-slowmotion.mp4"
with app.db.session(read_only=True) as db:
    video_id, _ = db.videos.by_filename(name)
    picks = db.videos.get(video_id)["picks"]["near"]
pipeline = app.pose()
video = str(app.data.video_path(name))
fps = pipeline.probe(video)[0]
stride = pipeline.stride(fps)
boxes, _, count = pipeline.estimator.track(video, stride=stride)

def selected(points):
    seeds = [(round(f / stride), x, y) for f, x, y in points]
    ids, switches = pipeline.stitcher.stitch(boxes, fps / stride, None, "near", seeds)
    print(len(ids), "of", count, "samples selected, switches at", switches)
    return ids

auto, picked = selected([]), selected(picks)
both = auto.keys() & picked.keys()
print("Different IDs", sum(auto[f] != picked[f] for f in both))
print("Automatic only", len(auto.keys() - picked.keys()))
print("Picked only", len(picked.keys() - auto.keys()))
PYTHON
```

## Evidence and splits

| Recording | Role | What it can establish |
|---|---|---|
| `Novak-Djokovic_Indian-Wells_2013_backhand_cut.mp4` | Development case for two-handed backhands | In the 21 December 2026 local export, frames 0–65 were reviewed. There are 48 racket annotations across 45 frames and 21 empty frames. Identify the player's racket in multi-racket frames before scoring. The clip and related source videos are training material. |
| `Murray-forehand-slowmotion.mp4` | Continuity and player-selection regression | Compare automatic and manually selected tracks across the four main shots. Only nine frames were labelled in that export. Keep the reserved labels sealed. Overlay counts alone cannot measure head accuracy. |
| Independent phone sessions | Validation and final evaluation on separate groups | Include forehands, backhands, serves, different camera angles, occlusions and empty intervals. Group related cuts by recording and player before splitting. Freeze the test set before model selection. |

For each run save the video and label fingerprints, source frame rate, pose stride, slow-motion factor if known, picks, dominant hand, camera view, shot boundaries, detector checkpoint, settings and code revision. Use original frame numbers. Report timing in video time when the capture rate is unknown.

## Paired protocol

1. **Cache the evidence.** Keep the original body keypoints, candidate boxes and five racket points with confidence. Preserve player IDs and cuts. Keep the labels in a separate scoring path. Choose the same player and hand for all methods.
2. **Establish the unmasked result.** Run raw selection, `none`, `interp`, `held` and the candidate on the same clip. Record the cases where the detector missed the racket naturally. This separates detection failure from the cost of reconstruction.
3. **Hide consecutive observations.** Use windows of **3, 5, 10 and 15 frames** at different swing phases, including acceleration and contact where annotated. Mask one window per run, inside a single continuous player track. Remove all racket candidates in that window before fitting. Recompute every dependent cue, including any racket-derived stroke prior. Never initialise from an unmasked fitted trajectory.
4. **Reconstruct in both directions.** Allow all offline methods to see the same surrounding frames. Report leading and trailing gaps separately from bracketed gaps. Evaluate cut boundaries and player switches as explicit cases where the tracker should stop.
5. **Score only supported targets.** Use the same target frames for every method. Preserve the distinction between visible, labelled-but-hidden and unlabelled points. Review empty frames for true absence versus full occlusion before counting false positives. Record missing predictions as misses in recall and PCK.
6. **Compare one change at a time.** Begin with the wrist pivot. Add the joint fit, racket shape, second hand, contact cue and learned motion prior in separate runs. Compare automatic player selection against a verified track to isolate errors upstream of the arm fit.

The existing [racket evaluator](../../src/ricardovsky/engines/racket/evaluate.py) and `make eval-racket` provide a starting point on RacketVision. Its `--wide` option masks the union of neighbourhoods around annotated frames. Dense annotations can hide the whole clip. The [local benchmark](../../src/ricardovsky/engines/racket/benchmark.py) runs each window separately.

## Scorecard for the future paired comparison

| Question | Measurement |
|---|---|
| Is the head in the right place? | Tip, base, sides and centre error in pixels and as a fraction of the labelled box's longer side. Report median and 90th percentile on paired predictions alongside PCK@0.1 over eligible labelled targets. |
| Is the racket pointing the right way? | Absolute shortest angle between predicted and labelled base-to-tip vectors in degrees. Exclude undefined axes and count exclusions. |
| Does it stay attached? | Report pivot-to-wrist distance and physical butt error separately. A pinned pivot can have zero wrist error while the head is entirely wrong. |
| Does it recover through gaps? | Recall, longest missing run, error by offset within the gap, time to reacquire and prediction rate on verified empty frames. Break down direct, filled and projected results. |
| Does motion remain useful? | Contact timing error against timed labels, peak timing shift, wrong-player frames, identity switches and corrections to previously accurate observations. |
| Can we trust the output? | Compare estimated uncertainty with actual held-out errors and report how accuracy changes as low-confidence results are withheld. |
| What does it cost? | Runtime per video minute and peak memory on the same hardware, with detector time reported separately. |

Report target counts and paired changes per recording, view, stroke and gap length. Overlapping windows share frames. Aggregate by recording or player when estimating uncertainty. Before opening the final test, agree on tolerances for accuracy, coverage, false positives and cost. Keep `held` as the default until a candidate improves masked head localisation on independent validation recordings while preserving clean-frame accuracy and identity boundaries.

See [evaluation integrity](../tld/0037-evaluation-integrity.md), [dataset management](../guide.md#freeze-a-dataset) and [results](../results.md).
