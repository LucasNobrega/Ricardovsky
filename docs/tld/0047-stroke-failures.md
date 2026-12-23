# TLD-0047: Stroke failures by video, player, camera and type

**Status:** Implemented · **Date:** 2026-12-23 · **PR:** [#159](https://github.com/LucasNobrega/Ricardovsky/pull/159)

## Goal
After each training, see where the stroke detector fails and why, to choose what to fix or label next. One score for the whole library hides that a single video can cause a third of the failures.

## Scope
**In:** a **Stroke failures** panel on Analytics → Experiments, counted from the held-out check (`make check-strokes`, [TLD-0039](0039-stroke-review-queue.md)).
**Out:** new trainings, a new command, the racket detector. Its saved validation numbers have no split by video, player or camera. What they do have is already under **Racket failure analysis**.

## Design
```text
make check-strokes    saves, with each video's strokes, where its pose file has no player
GET /api/analytics    stroke_failures: labels against those strokes, one table per grouping
```

Each label ends in one column, and each detection too:

| Column | Meaning |
|---|---|
| Right | The right moment and the right type |
| Wrong type | The right moment, another type |
| Badly timed | The detection overlaps the label but its contact does not match |
| Missed | No detection for the label |
| False alarm | A detection without a label. Some are strokes nobody labelled |

- **The scores add up.** The pairs are the evaluation's (`domain/matching.py`). Precision, recall and F1 ask for the right moment and type, so the total F1 is the evaluation's "time and type F1". A test checks it.
- **By type,** a label counts in its own type and a detection in the type it names, so precision and recall are the class's.
- **Causes.** A missed stroke is **no player** when the pose file has nobody for most of it, or **merged** when one detection covers it and another label. A false alarm is **split** when it is a second detection of a stroke already found.
- **Too few.** A group under 30 labelled strokes is marked and comes last: its recall is known to ±18 points at best. So is a player, camera or type seen in one video, since that says how the video goes.
- **Unspecified** is its own group. Nothing is guessed from file names.
- With a frozen split, the final test stays out and only reviewed footage counts.

## First reading (23 December, 28 videos, 2,103 labelled strokes)

| Right | Wrong type | Badly timed | Missed | False alarms | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,597 | 121 | 39 | 346 | 490 | 0.71 | 0.76 | 0.734 |

- **Missed:** 171 no player (49%), 150 of them in one video, and 52 merged (15%).
- **False alarms:** 137 split (28%).
- **Types:** the most common mistakes are backhand read as slice (42), forehand as backhand (26) and backhand as forehand (25).
- **Camera and player view are unspecified in 22 of the 28 videos,** 77% of the strokes. Those two tables say little until they are filled in.

## Risks
- Each video is read by one of four nets, trained once. A small change between two checks can be chance.
- Sets saved by an earlier check have no pose gaps, so "no player" stays at zero until the next `make check-strokes`.

## Acceptance criteria
- [x] Every table adds up to the evaluation's matches, right types and F1.
- [x] The final test stays out with a frozen split.
- [x] The panel works in the browser test, without horizontal scroll at 1366 px.
