# Ricardovsky

**Find a tennis stroke, replay the contact and inspect how the player moved.**

[![CI](https://github.com/LucasNobrega/Ricardovsky/actions/workflows/ci.yml/badge.svg)](https://github.com/LucasNobrega/Ricardovsky/actions/workflows/ci.yml)

Ricardovsky is a local tennis video analysis app. Start with a recording from
behind the baseline. Follow the player, ball and racket through a swing, then
step through the original frames to check what the software detected.

[Local setup](docs/guide.md#setup) · [Architecture](docs/architecture.md) · [Algorithms](docs/algorithms/README.md) · [Analytics](docs/guide.md#analytics) · [Model experiments](docs/mlops.md) · [Roadmap](docs/roadmap.md)

## Review a forehand

| In the app | What to look for |
|---|---|
| **Home → Upload video** | Check that the whole court and the player stay in view. |
| **Strokes → Pipeline** | Run court and body pose, then ball and racket tracking and stroke detection. Racket detection requires trained weights. |
| **Player** | Select a forehand. Toggle the skeleton, court and ball trail. Step one frame at a time with `,` and `.` to check contact. |
| **Stroke sets** | Compare an automatic run with your own labels. Keep the preferred set for library totals. |
| **Motion** | Compare when pelvis, trunk, elbow and racket reach peak angular speed relative to contact. |

**What one camera can show.** The motion chart describes movement in the image.
A swing towards the net can look slow from behind. Racket speed is an estimate
and depends on visible keypoints, perspective and scale. See the
[motion model](docs/tld/0029-motion-model.md) for assumptions.

## Explore the training data

The [Analytics dashboard](docs/guide.md#analytics) shows which strokes are missing from the training set and where two experiments disagree. The final test footage stays out of the review list.

| [Dataset overview](docs/screenshots/analytics-dataset.png) | [Experiment comparison](docs/screenshots/analytics-experiments.png) |
|---|---|
| ![Stroke distribution, contact timing and recording diversity](docs/screenshots/analytics-dataset.png) | ![Per-class F1, event scores and a contact confusion matrix](docs/screenshots/analytics-experiments.png) |

*Dashboard previews use synthetic data. [View the mobile layout](docs/screenshots/analytics-mobile.png).*

## How the analysis works

```mermaid
flowchart LR
    V[Video] --> C[Court and player pose]
    V --> B[Ball and racket tracks]
    C --> S[Stroke timing and type]
    B --> S
    S --> R[Replay and motion charts]
    R --> L[Manual labels]
    L --> E[Offline evaluation and training]
```

FastAPI serves a vanilla JavaScript player. A separate Python worker runs
OpenCV and PyTorch jobs, with SQLite tracking progress and results. The
[operator guide](docs/guide.md) covers labels, settings, training and tests.

### Which method finds more strokes?

On one Ferrer broadcast clip, the temporal network classified strokes well
but matched fewer events than the fusion method. Trained on 2,090 strokes it
now leads on both and is the default ([results](docs/results.md#strokes)). The hybrid kept
fusion's timing and used the network to name each stroke.

| Method | Detection F1 | Correct type among matches | Combined F1 |
|---|---:|---:|---:|
| Fusion | 0.88 | 89/151 | ≈0.52 |
| Temporal network | 0.72 | 128/133 | ≈0.69 |
| Hybrid | 0.88 | 145/151 | ≈0.84 |

For these 176 live labels, a detection matched anywhere inside a labelled
stroke interval. This measures event detection. Contact timing needs frame-level labels.
The [full experiment](docs/tld/0033-hybrid-stroke-spotter.md) covers two
players across three videos. Performance on club players' phone recordings
remains an open question.

## Run locally

The current release is for a trusted local machine. The library is shared
and has no user accounts. Keep the service on localhost.

1. Follow the [installation steps](docs/guide.md#setup) for Python 3.12+, Docker Compose and the Linux host worker.
2. On a fresh installation, run `make deploy` and open [localhost:8000](http://localhost:8000). Redeploying interrupts active worker jobs.
3. Upload a short MP4, WebM or MOV. Try [manual labelling](docs/guide.md#manual-and-live-labels) while preparing model weights.

The [engineering review](docs/evaluation-2026-12-20.md) explains the main
risks. The [delivery plan](docs/roadmap.md#delivery-plan) prioritises a
replayable example, evidence from phone recordings and a private pilot.
