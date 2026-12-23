# TLD-0046: The frozen evaluation set

**Status:** Implemented, the freeze still to do · **Date:** 2026-12-23 · **PR:** [#161](https://github.com/LucasNobrega/Ricardovsky/pull/161) · Uses the split file of [TLD-0037](0037-evaluation-integrity.md), never frozen until now

## Goal
Our racket validation score rests on 2 recordings: 174 labelled frames, but only 37 moments at least 0.5 s apart. The last promotion was decided by 3 keypoints of 662. Freeze a validation set of many different recordings, and a final test kept apart, for the racket detector and the stroke spotter.

## The partition
55 recordings. A moment is a labelled frame at least 0.5 s after the last one counted.

| | Recordings | Racket frames | Moments | Labelled strokes | Named players | Recordings without a player of train |
|---|---|---|---|---|---|---|
| Train | 29 | 855 | 680 | 1,378 in 15 | 12 | |
| Validation | 15 (was 2) | 466 | 308 (was 37) | 420 in 8 | 10 | 12 |
| Final test | 11 | 601 | 211 | 305 in 5 | 9 | 3 |

- **The final test is today's test set**, unchanged. Its labels were not read for this design, only counted. No racket model trained on it. For strokes it is not untouched: today's stroke model trained on 4 of the 5, and the held-out checks scored them. It becomes a clean test for the first stroke model trained on the split.
- **Validation keeps its 2 recordings and takes 13 from train.** They were chosen for players train does not have, then for what was missing: seen from behind, from the front and from the side; 400x300 to 2560x1440; rackets under 64 px (123), up to 128 px (182) and larger (182); 199 forehands, 168 backhands, 26 slices, 27 serves; one recording with exact contact times.
- **Train loses 25 % of its racket frames and 23 % of its strokes.** Going from 774 to 1,147 of our frames gave no measurable gain ([results](../results.md)), so this should cost little.
- **Today's two racket models have trained on most of the new validation:** both on 10 of the 15, the latest one also on 3 more. Only the 2 old recordings are new to both. The set serves the next training, not a comparison of these two.

## Rules
**Footage is kept apart, not players.** TLD-0037 also keeps a player in one partition. Compilations show many players, so that rule joins 31 of the 55 recordings by the names in their titles, and 40 if an unnamed player can be anyone. That group holds training and test recordings, so no split is possible. `--by footage` links recordings of one session or one source only: 50 groups. The score then answers "a recording we never saw", not "a player we never saw". The preview prints how many recordings have no player of train, and `--by player` stays the default.

**The library goes on changing after the freeze.** With TLD-0037's file, each of these stopped or silently narrowed the work. Now, with `--by footage`:

| What happens | Before | Now |
|---|---|---|
| A video is added | never trained on, never proposed for labelling, not in Review | it trains, and never evaluates |
| The same file comes back under a new name | the same | no role if it is exactly as long as an evaluation recording |
| A player is named on the page | training, export, Review and active learning refuse | nothing |
| A training video is removed or replaced | the same refusal | nothing. An evaluation video still refuses |
| No reviewed stretches in the file | every stroke command refuses | a stroke recording counts whole, as it does today |
| A labelled video has no pose yet | stroke training refuses | it is skipped, unless it is in validation |
| The first racket model trained on the split | loses to a current model that trained on our validation | RacketVision's validation decides that one time |

**A score per recording.** One recording has 409 frames in a row, which count as 28 moments. The racket scores now also show the mean of the recordings' own PCK@0.1, next to the one over all keypoints. Promotion still uses the latter.

## To freeze
1. Decide on the racket model waiting today: after the freeze, weights trained before it are refused.
2. The owner confirms the guesses in the draft: which recordings share a session, and the reviewed stretches, if any.
3. Put the draft at `data/splits/recordings.json`, then `make split-dataset ARGS="--by footage"` to check the counts, and `make split-dataset ARGS="--by footage --freeze"`.
4. `make dataset-racket`, then `make kaggle-train` when a training is wanted. `make train-strokes` and `make promote-model` before `make eval-strokes`: the stroke model of today has seen the validation recordings.

A draft that is not frozen stops training, export and Review, so steps 3 and 4 belong together.

## Open
- **Reviewed stretches** say "every stroke in here is labelled". Only the owner knows. Without them, a real stroke nobody labelled counts as a false alarm, as today. They cannot be added after the freeze.
- **A fair comparison of today's two models now** would need test recordings, the only ones new to both. Moving 4 of the 11 gives 6 recordings and 120 moments. It costs a final test of 7 recordings and 128 moments instead of 11 and 211, and those 4 are used up. Not done.
- **Footage used twice.** Comparing keyframes found 4 groups of recordings with shared footage, all inside train. The final test was not opened, so it was not compared. A crop or a mirrored copy would be missed.

## Not doing
- Promotion by the mean of the recordings: one more change of rule at the same time. Later, with scores to look at.
- Moving a recording later: a changed partition is a new file, and scores before and after do not compare.

## Acceptance criteria
- [x] the draft freezes on a copy of the data, and export, stroke training, check, evaluation, Review, active learning and the Kaggle upload run on it (with a stand-in for the `kaggle` command)
- [x] one test per rule in the table, in `tests/test_splits.py`
- [ ] the owner confirms the guesses, and the real data is frozen
- [ ] the first racket model trained on the split
