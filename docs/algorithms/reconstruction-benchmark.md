# Can we recover the racket through a missed swing?

**Proposed experiment for [motion reconstruction](motion-reconstruction.md).** Compare the new arm fit with the existing [held tracker](current-pipeline.md#4-racket-and-dominant-wrist) on exactly the same missing observations. The experiment below has no results yet.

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

The existing [racket evaluator](../../src/ricardovsky/engines/racket/evaluate.py) and `make eval-racket` provide a starting point on RacketVision. Its `--wide` option masks the union of neighbourhoods around annotated frames. Dense annotations can hide the whole clip. The proposed local benchmark needs a separate loop over individual windows.

## Scorecard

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
