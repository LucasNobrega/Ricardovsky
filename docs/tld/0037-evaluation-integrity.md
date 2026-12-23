# TLD-0037 · Reviewed footage and independent recording groups

21 December 2026 · [Operator guide](../guide.md#freeze-a-dataset) · [Roadmap](../roadmap.md#data-science-opportunities)

## Question

Can we estimate how well a selected model works on other players? A clip from the same practice or match can expose the same people and camera setup. Separating files alone leaves that risk. Counting unreviewed footage as negative examples also changes precision as the annotator works through a video.

## Partition before fitting

`make split-dataset ARGS=--init` reads library metadata into a private draft. The operator knows which files came from a common source, which people occur in multiple recordings and which minutes were checked. Neither a date nor a filename establishes those facts.

The [partitioner](../../src/ricardovsky/domain/splits.py) builds connected components. A common player ID, database player, session ID or source match links recordings transitively. IDs are case-insensitive within each category. A manual assignment pins its entire component. Conflicts, fewer than three groups or an empty partition prevent freezing.

Sort unpinned groups deterministically by a hash of the seed and first filename. Assign each group to the partition with the smallest count relative to its target share (70% training, 15% validation, 15% test). The shares apply to groups. Video counts, durations and class balance can differ substantially. Review the counts and pin groups before freezing. Reserve genuinely unseen footage for the final test. Past experiments cannot be made independent retroactively.

The [split loader](../../src/ricardovsky/worker/splits.py) verifies a versioned JSON snapshot and its checksum. The frozen assignment is an allowlist. Changes to a selected recording's database player or duration invalidate it. New clips stay out. [TLD-0046](0046-frozen-evaluation.md) adds grouping by footage alone, where they train. A draft alone blocks routine fitting and evaluation until resolved. Frozen training rejects legacy holdout flags. With neither file, legacy runs continue as exploratory diagnostics.

## What counts as a negative?

A reviewed interval says every stroke in that window has been labelled, including the possibility of none. An empty interval list contributes no stroke examples. Ranges are half-open in seconds. They must be ordered, disjoint and within the recording. Adjacent ranges merge. A boundary through a stroke fails validation. The scorer discards predictions outside reviewed windows and matches independently within each one. Training crops and frame scoring use separate sequences for each reviewed window.

The [evaluator](../../src/ricardovsky/engines/strokes/evaluate.py) reserves one-to-one timed pairs at ±150 ms first, nearest first. In a mixed window, remaining predictions inside live spans go to live scoring, including duplicates. Remaining background predictions go to the timed denominator. Live-only windows count all their predictions as live. Negative windows count false alarms even with no labels. The alternative timing tolerances use the same timed pool.

The primary event summary sums the two disjoint pools. Each reviewed prediction counts once. Detection F1 uses matched pairs. Joint F1 requires a match with the correct type. Live matches provide no evidence of exact contact timing. Reports also show timing error on matched contacts, class counts, confusion and ignored predictions. Per-run manifests store event totals by method and the split fingerprint. Comparisons suppress accuracy deltas when protocols or split fingerprints differ.

## Selecting and evaluating models

- Stroke training fits on train and scores validation. Routine scoring uses validation. Only explicit final scoring reads test labels for metrics. The freeze step reads annotations to check boundaries. Learned and hybrid scoring require a checkpoint with matching split metadata and checksum.
- Racket export uses the same assignments, mapping validation to YOLO's `val`. Completed frame annotations determine coverage independently of stroke intervals. Promotion compares validation PCK. The Kaggle archive excludes test frames. An accompanying receipt binds imported weights to the local split and development label digest. Final detector scoring is separate from promotion.
- Public RacketVision evaluation and earlier repeated test runs are development evidence. The grouping guarantees cover declared local recordings only. Checksums detect drift in covered metadata. They cannot prove that two different names refer to unrelated footage, verify independent upstream weights or establish that a reviewer finished labelling.
- Keep the final model, labels, footage and report together. Final commands are explicit and repeatable. If a score informs a change, treat that footage as validation and reserve new test groups.

## Tests

[Regression tests](../../tests/test_splits.py) use synthetic intervals, local temporary manifests and stubbed training. They cover mixed labels, duplicates, false alarms, time gaps, linked groups, conflicting assignments, selection boundaries, stale exports and import receipts. A real-data benchmark requires reviewed metadata and independent players.
