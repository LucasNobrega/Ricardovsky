# TLD-0036: Stroke experiments and model promotion

**Status:** Implemented with synthetic tests, real-data rehearsal pending · **Date:** 2026-12-20 · [Roadmap](../roadmap.md#delivery-plan)

## Goal

A developer can answer three questions about a stroke model. What produced it? How did it perform on the same footage as another model? How do we restore the previous weights?

Previously [train-strokes](../../src/ricardovsky/worker/cli.py) wrote to the default inference path even with `--test` or `--test-camera`. A holdout experiment could therefore replace the model used by [learned](0031-learned-stroke-spotter.md) and [hybrid](0033-hybrid-stroke-spotter.md). Its event reports also disappeared with the terminal output.

**Decision.** Every training invocation creates a separate run. Only explicit promotion or rollback changes the default stroke checkpoint. Keep the registry on the local filesystem under the configured data root. The CLI needs no new service, database migration or queue.

## Commands

Examples use A and B standing for run IDs printed by the CLI.

| Command | Effect |
|---|---|
| `make experiment-strokes ARGS="--test match.mp4 --seed 7"` | Train and score one candidate. Print its ID and directory. |
| `make train-strokes` | Same isolated path, using all eligible videos. Existing flags remain available. |
| `make experiments` | List IDs, UTC start times, state, split counts, scores and the active default model. |
| `make compare-experiments ARGS="A B"` | Show differences in inputs, settings and metrics from saved records. |
| `make promote-model ARGS="A"` | Verify and install one completed candidate, preserving the previous default. |
| `make rollback-model` | Restore the previous checkpoint and its matching metadata. |

Listing and comparison read manifests only. They must work without Torch, a GPU, a live database or access to the original videos. Promotion and rollback do not submit jobs, switch the selected algorithm, change custom weight paths or restart the worker. A model already cached in memory stays loaded until the engine is recreated.

## Run lifecycle and provenance

Use the UTC start time plus a random suffix and create the run directory exclusively. Treat IDs as single path components and reject paths outside the registry. Two runs started in the same second must remain independent.

```text
<data>/experiments/strokes/<run-id>/
    manifest.json
    strokes-tcn.pt
    report.md
```

1. Create a versioned manifest in state `running`. Record the ID, UTC start, Git revision and dirty flag, Python and package versions, platform and device. Mark unavailable values explicitly.
2. Resolve the split once. Record filenames, cameras, handedness, label counts, skipped files and reasons. Reject an empty training set, missing requested videos or an empty requested holdout before training.
3. Fingerprint the inputs actually consumed. Hash canonical labels and relevant video and court metadata plus the pose and object inputs used. Record missing optional inputs explicitly. Keep separate training and evaluation fingerprints. Reuse the same evaluation inputs across spotters or reject changed inputs. A hash detects drift but cannot reconstruct deleted data.
4. Record effective training parameters including seed, steps, speed augmentation, width, batch size, learning rate, cue settings and spotter parameters. Pass the recorded seed to the trainer.
5. Save frame accuracy, per-class F1 and frame counts for each available split. Preserve the held-out learned, hybrid and fusion reports with event counts, tolerances and scores. Separate exact contacts from live intervals. Mark absent holdout results as unavailable.
6. Write artifacts via temporary files and atomic replacement. Publish `completed` last with finish time and checkpoint SHA-256. On a handled failure or interruption, record `failed` and the reason. An abrupt exit may leave an unfinished run. Only completed runs are eligible for promotion.

Keep `--out` as an optional extra export of the checkpoint and JSON sidecar. Refuse existing destinations, managed registry paths and inference paths, including aliases. See the [operator guide](../guide.md#stroke-experiments).

## Comparison and release

Compare scores only for matching evaluation fingerprints, label protocols and tolerances. Otherwise show the mismatch and raw results without ranking or deltas. Identify changes in training inputs separately. A run trained on all eligible data has no independent holdout score. Promotion is a deliberate operator decision.

Serialise release operations with a filesystem lock. Verify the candidate's identity, state, checksum and checkpoint compatibility before touching the default. Snapshot the current weights and sidecar, including a legacy model with no sidecar. Record an absent previous model explicitly on first install.

Stage files on the destination filesystem. Replace `models/strokes-tcn.pt` atomically so readers only see complete weights. The JSON sidecar is a separate write. Keep a recovery record until both files agree, and reconcile interrupted releases against the checkpoint digest before the next release operation. Preserve the previous version on failure. Re-promoting the active run must leave the rollback target intact. Rollback after first install restores the original absence of a model.

## Evidence from [synthetic tests](../../tests/test_experiments.py)

Use temporary data roots, synthetic labels, a stub trainer and fixture checkpoints. No live jobs, service changes or real training are required for these checks.

- [x] Full-data, video holdout, camera holdout and failed runs leave existing inference files byte-for-byte unchanged.
- [x] Missing holdouts fail before training. Overlapping runs get unique IDs. Unsafe exports and invalid run IDs are rejected.
- [x] Changed labels or tracks invalidate comparison. Matching inputs show score differences. Missing metrics stay distinct from zero.
- [x] Invalid, unfinished and corrupted candidates cannot be promoted. Listing tolerates incomplete runs.
- [x] Promote A, promote B, roll back and verify A's bytes and metadata. Cover legacy weights, first install, repeated promotion and interrupted writes.
- [x] Document the compatibility change and demonstrate the commands on temporary fixtures before release.

## Out of scope

Racket promotion stays on its [existing path](0027-own-racket-dataset.md). Player-disjoint split policy, mixed-label scoring corrections, dashboards, automatic model selection and remote artifact storage belong to separate changes.
