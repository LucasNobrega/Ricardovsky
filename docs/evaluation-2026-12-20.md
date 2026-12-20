# Ricardovsky engineering and product evaluation

20 December 2026 · AI-assisted review by Codex of [10e3a7c](https://github.com/LucasNobrega/Ricardovsky/commit/10e3a7c)

**Portfolio verdict — 7.5–8/10.** Ricardovsky could be a flagship project for
applied ML and computer vision roles. Its strongest story is how a player can
inspect predictions, correct them and contribute training data. The engineering
is ahead of the evidence for accuracy on amateur footage and the experience
a club player gets on first use.

The review covered source, tests, CI, design records, architecture and roadmap.
The full `make test` rerun passed, including Ruff and 13 test modules. The
reviewer did not train models, independently reproduce the reported scores,
benchmark GPU performance or test the UI in a browser. UX observations come
from the source and documented workflows. The scores below are subjective
judgements about an independent portfolio project. Recommendations are proposals
for the [roadmap](roadmap.md).

## Scorecard

| Area | Out of 10 | Assessment |
|---|---:|---|
| Originality | 9 | A memorable application with real annotation and analysis needs |
| Software engineering | 8.5 | Clear boundaries and persistent job management |
| Computer vision | 8 | Multiple interacting tracking and geometry problems |
| Machine learning | 7.5 | Useful baselines and hybrid experiments |
| Deep learning | 7 | Appropriate temporal model with limited validation |
| Data science | 6.5 | Too few independent players and sessions |
| MLOps | 7 | Training and evaluation tooling with gaps in model promotion |
| Testing | 8 | Broad automated coverage |
| UX and product | 6 | Analyst controls dominate the player journey |
| Engineering documentation | 8 | Detailed design decisions and experiments |
| GitHub presentation | 4.5 | The README hides the strongest results |
| Public deployment | 4 | Designed for trusted local use |
| Portfolio potential | 9.5 | A working demo and credible benchmarks would stand out |

## Engineering and operations

The [architecture](architecture.md) keeps GPU dependencies out of the FastAPI
process. The [worker](../src/ricardovsky/worker/worker.py) supports progress,
cancellation, heartbeats, exclusive locking and crash recovery. SQLite migrations
preserve existing work. Configurable engines keep earlier algorithms available
for comparison. CI exercises the API, worker, geometry, tracking, models and
selected JavaScript behaviours.

As the application grows, make service dependencies explicit where global
`App.get()` makes isolation difficult. Move training, scoring and promotion
out of the [worker CLI](../src/ricardovsky/worker/cli.py) into independently
testable operations. Document tested CPU and GPU environments, lock dependencies
and provide a small example that runs without a GPU.

## Vision and measurement quality

Court calibration, player identity across camera changes, ball tracking, racket
keypoints and stroke timing interact. A missing racket around contact can shift
the inferred contact frame and distort downstream measurements. Preserve the
provenance of detected, interpolated and manually corrected points. Calibrate
quality indicators against labels and suppress unreliable measurements.

The [motion model](../src/ricardovsky/domain/motion.py) estimates 2D kinematics.
Depth motion is missing and racket orientation changes the apparent length used
for scale. Keep the existing caveat visible beside measurements. Describe these
as experimental image-plane estimates. Validate speed, joint angles and peak
timing against synchronised views, high-frame-rate footage and independent
landmarks before drawing coaching conclusions.

## Stroke recognition and experimental evidence

The [temporal network](../src/ricardovsky/engines/strokes/learned.py) uses
position, visibility and velocity for 17 joints at 25 FPS. Dilated convolutions
cover about 2.5 seconds. This is a sensible starting point for a small dataset.
The hybrid approach keeps fusion's event timing and uses the network for type.

The [original hybrid comparison](tld/0033-hybrid-stroke-spotter.md) reported
the following results across three broadcast videos and two players.

| Held-out clip | Method | Detection F1 | Right type among matches | Time and type F1 |
|---|---|---:|---:|---:|
| Ferrer | Fusion | 0.88 | 89/151 | ≈0.52 |
| Ferrer | Learned | 0.72 | 128/133 | ≈0.69 |
| Ferrer | Hybrid | 0.88 | 145/151 | ≈0.84 |
| Djokovic IW | Fusion | 0.91 | 14/15 | 0.85 |
| Djokovic IW | Learned | 0.69 | 12/12 | 0.69 |
| Djokovic IW | Hybrid | 0.91 | 15/15 | 0.91 |

Ferrer had 176 live intervals. A predicted contact anywhere inside the interval
could match. The last column for Ferrer was derived. Indian Wells had 16 timed
contacts scored within ±0.15 seconds. **The 96% on Ferrer describes matched
events only.** These results support further testing on phone footage. The
later speed augmentation experiment also shows why to report regressions
alongside improvements, with hybrid slow-motion serve typing falling from
33/37 to 31/37.

## Evaluation and model lifecycle priorities

1. **Isolate experiments.** The [training command](../src/ricardovsky/worker/cli.py)
   saves to `data/models/strokes-tcn.pt` by default even with `--test`. A
   holdout run can replace inference weights. Use separate run directories and
   explicit promotion. Record dataset version, configuration, seed, commit,
   hardware, weights and metrics.
2. **Protect the test set.** Racket promotion repeatedly selects candidates
   using test scores. Treat those datasets as validation and reserve a fresh
   final test set. Group splits by player, session and source match.
3. **Track annotation coverage.** The [evaluator](../src/ricardovsky/engines/strokes/evaluate.py)
   scores all predictions separately against timed and live labels. Mixed or
   partial annotation can turn genuine strokes into false positives. Define
   covered intervals and test both mixed and partially labelled videos.
4. **Measure generalisation.** An initial collection goal is 20–30 players,
   50–100 sessions and 3,000–5,000 strokes across five or more courts and
   several devices. Include left-handers, varied skill levels, lighting and
   frame rates. These are planning targets. Report uncertainty and results
   by player, camera and recording quality.

Publish keypoint accuracy, identity switches, court reprojection error, ball
and bounce localisation, event precision and recall, timing errors, macro-F1,
confusion matrices and movement error. Include failure examples and processing
cost per minute alongside quality measures.

## Player experience and portfolio

The [home page](../web/index.html) emphasises manual labelling. A club player
should be able to upload, check the camera, pick themselves, run analysis and
review a session summary. Make each stroke type a playable list. Keep court
editing, annotation, pipeline settings and comparisons in an advanced workspace.

Lead the README with a short visual walkthrough, supported and experimental
features, an architecture diagram, benchmark limitations and a quick start.
A public read-only demo with precomputed overlays on footage cleared for
publication would let visitors inspect the work without GPU access or uploads.

For interviews, demonstrate an actual failure and correction. Explain the
hybrid trade-off, split design, monocular limitations, worker recovery and
inference cost. With AI-assisted development, the strongest evidence of
ownership is being able to reproduce, explain and debug these decisions.

## Deployment and proposed sequence

[Compose](../compose.yaml) binds to localhost. Retain that boundary for the
current shared library. Before accepting public uploads, add authentication,
per-user access checks, storage and compute quotas, retention and deletion
controls, TLS, monitoring and tested backups. Review rights for footage, data,
weights and dependencies. Benchmark processing time, RAM, VRAM, storage,
failures and cost per session before choosing hardware.

| Suggested period | Deliverable |
|---|---|
| Weeks 1–2 | Visual README, walkthrough and read-only demo |
| Weeks 3–4 | Isolated experiments, split protocol and amateur recordings |
| Week 5 | Reproducible benchmarks and failure analysis |
| Week 6 | Player report and stroke playlists |
| Week 7 | Private deployment with access controls and monitoring |
| Week 8 | Observe real players using the product and revise the release |

Adjust the schedule to data availability. Defer multi-camera analysis and
automated coaching until the single-camera workflow is useful and validated.
The next product milestone is a player independently reviewing their own
recording and finding a reason to return.
