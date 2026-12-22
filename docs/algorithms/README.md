# Algorithm architecture

How does Ricardovsky get from a video to a stroke, and which parts of the answer are observations or estimates?

| Document | Status | Use it to |
|---|---|---|
| [Current pipeline](current-pipeline.md) | Implemented | Trace a frame from court and player selection through tracking, stroke detection and movement analysis. Find the relevant code and failure modes. |
| [Motion reconstruction](motion-reconstruction.md) | Offline joint fit implemented | Design a joint model of the player, racket and ball. Start with the dominant arm in one camera. |
| [Reconstruction benchmark](reconstruction-benchmark.md) | Paired replay implemented | Replay isolated detection gaps and measure how accurately the trackers recover the racket. |
| [Supporting arm, impact and phase priors](motion-cues.md) | Offline experiments | Run isolated comparisons and annotate training phases. |

## Viewing the diagrams in VS Code

Open a Markdown file and press **Ctrl+Shift+V** (**Cmd+Shift+V** on macOS). If the diagram area is blank and **Mermaid Markdown Features** is built in, open Extensions, find **Markdown Preview Mermaid Support** (`bierner.markdown-mermaid`) and choose **Disable (Workspace)**. Run **Developer: Reload Window** to refresh the preview. The two renderers can clear each other's output.

## Current algorithm inventory

These are the built-in defaults in [config.py](../../src/ricardovsky/config.py) and the alternatives registered by the [engine catalogue](../../src/ricardovsky/engines/catalog.py). Each row corresponds to one setting in [ricardovsky.example.toml](../../ricardovsky.example.toml). An installation can override any of them. For example, a video processed with `strokes.spotter = "rules"` uses pose alone even if the ball and racket overlays are visible.

| Setting | Default | Alternatives | Responsibility |
|---|---|---|---|
| `court.detector` | `line_fit` | — | Fit court markings and follow the camera |
| `pose.estimator` | `yolo` | — | Estimate body joints and track people |
| `pose.stitcher` | `largest` | `height` | Choose the player for each court half, respecting manual picks |
| `pose.smoother` | `savitzky_golay` | `adaptive` | Fill short gaps and reduce jitter |
| `ball.detector` | `tracknet_v3` | — | Produce ball candidates from consecutive frames |
| `ball.picker` | `nearest` | `kalman` | Associate candidates across frames |
| `ball.tracker` | `quadratic` | `ballistic` | Fit flights and bridge gaps |
| `ball.events` | `court` | — | Classify flight transitions as hits or bounces |
| `racket.detector` | `yolo` | `guided` | Detect a box and five racket points |
| `racket.selector` | `wrist` | — | Choose the near player's racket |
| `racket.tracker` | `held` | `interp`, `none` | Fit the racket over time and attach it to the wrist |
| `strokes.spotter` | `fusion` | `rules`, `learned`, `hybrid` | Estimate stroke intervals, contact and type |

Camera geometry, appearance grouping, movement and swing analysis are additional computations outside this table. Training switches for neural models are listed in [stroke experiments](../stroke-experiments.md).

## Where to record changes

- When an algorithm ships, update its row and the relevant [pipeline section](current-pipeline.md). Record inputs, assumptions, fallback behaviour and how to evaluate it.
- Keep design proposals separate until implementation. Link the experiment, decision and remaining limitations when a proposal moves into production.
- Keep service boundaries and file formats in [system architecture](../architecture.md), training and promotion in [MLOps](../mlops.md), measured outcomes in [results](../results.md) and scheduling in the [roadmap](../roadmap.md). The [theory guides](../theory/README.md) explain the underlying concepts.
