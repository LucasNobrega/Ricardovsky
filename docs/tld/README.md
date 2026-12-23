# Top-Level Designs

| # | Title | Status | PR |
|---|---|---|---|
| [0001](0001-ci-cd.md) | CI/CD pipeline | Implemented | [#3](https://github.com/LucasNobrega/Ricardovsky/pull/3) |
| [0002](0002-video-database.md) | Video and stroke database | Implemented | [#4](https://github.com/LucasNobrega/Ricardovsky/pull/4) |
| [0003](0003-video-library-player.md) | Video library and player | Implemented | [#6](https://github.com/LucasNobrega/Ricardovsky/pull/6) |
| [0004](0004-stroke-labeling.md) | Stroke labelling | Implemented | [#6](https://github.com/LucasNobrega/Ricardovsky/pull/6) |
| [0005](0005-home-and-labelling-pages.md) | Home page and Labelling page | Implemented | [#7](https://github.com/LucasNobrega/Ricardovsky/pull/7) |
| [0006](0006-body-skeleton-overlay.md) | Body skeleton overlay | Implemented | [#8](https://github.com/LucasNobrega/Ricardovsky/pull/8) |
| [0007](0007-video-pipeline-runs.md) | Video upload and pipeline runs | Implemented | [#9](https://github.com/LucasNobrega/Ricardovsky/pull/9) |
| [0008](0008-application-configuration.md) | Application configuration | Implemented | [#12](https://github.com/LucasNobrega/Ricardovsky/pull/12) |
| [0009](0009-architecture-and-code-structure.md) | Architecture and code structure | Implemented | [#10](https://github.com/LucasNobrega/Ricardovsky/pull/10) |
| [0010](0010-automatic-stroke-classification.md) | Automatic stroke detection and classification (evaluation) | Implemented | [#13](https://github.com/LucasNobrega/Ricardovsky/pull/13) |
| [0011](0011-ball-and-racket-tracking.md) | Ball and racket tracking | Implemented | #25, #30 |
| [0012](0012-stroke-sets.md) | Stroke sets (several per video) | Implemented | [#14](https://github.com/LucasNobrega/Ricardovsky/pull/14) |
| [0013](0013-managed-worker.md) | Managed worker (started by deploy, location in the settings) | Implemented (phase 1) | [#16](https://github.com/LucasNobrega/Ricardovsky/pull/16) |
| [0014](0014-court-geometry.md) | Court geometry (court per camera shot, overlay, hand corrections) | Implemented | [#21](https://github.com/LucasNobrega/Ricardovsky/pull/21) |
| [0015](0015-object-oriented-structure.md) | Object-oriented structure, pluggable algorithms | Implemented | #31, #32, #33, #34, #35 |
| [0016](0016-strokes-v2-fusion.md) | Strokes v2: fusion of pose, ball and racket (#40) | Implemented | [#59](https://github.com/LucasNobrega/Ricardovsky/pull/59) |
| [0017](0017-player-on-court.md) | The player on the court (feet in metres, near/far, court map) | Implemented | [#38](https://github.com/LucasNobrega/Ricardovsky/pull/38) |
| [0018](0018-movement-stats.md) | Movement stats (speed, distance, steps, split steps, stance at contact) | Implemented | [#41](https://github.com/LucasNobrega/Ricardovsky/pull/41) |
| [0019](0019-near-player-by-court.md) | The near player by court half, in the pose step | Implemented | [#44](https://github.com/LucasNobrega/Ricardovsky/pull/44) |
| [0020](0020-videos-folder.md) | The videos in their own folder, the folders and port as settings | Implemented | [#45](https://github.com/LucasNobrega/Ricardovsky/pull/45) |
| [0021](0021-court-follows-the-camera.md) | The court follows the camera (#23) | Implemented | [#47](https://github.com/LucasNobrega/Ricardovsky/pull/47) |
| [0022](0022-both-players.md) | Both players: the far player tracked, near / far / both | Implemented | [#55](https://github.com/LucasNobrega/Ricardovsky/pull/55) |
| [0023](0023-pick-the-player.md) | Pick the player: a click, followed by the pose step (#49) | Implemented | [#56](https://github.com/LucasNobrega/Ricardovsky/pull/56) |
| [0024](0024-trim-dead-time.md) | Trim dead time: the rallies from the ball track, Skip dead time on the page (#52) | Implemented | [#60](https://github.com/LucasNobrega/Ricardovsky/pull/60) |
| [0025](0025-capture-guide.md) | Capture guide and camera check (#50) | Implemented | [#57](https://github.com/LucasNobrega/Ricardovsky/pull/57) |
| [0026](0026-training-data-page.md) | Training data page: frames labelled for our models, rackets first | Implemented | [#65](https://github.com/LucasNobrega/Ricardovsky/pull/65) |
| [0027](0027-own-racket-dataset.md) | Our racket labels into training: export, split by video, promotion | Implemented | [#66](https://github.com/LucasNobrega/Ricardovsky/pull/66) |
| [0028](0028-racket-tracking.md) | The racket tracked as a body held in the hand | Implemented | [#61](https://github.com/LucasNobrega/Ricardovsky/pull/61) |
| [0029](0029-motion-model.md) | The motion model: strokes as movement of a body chain | Implemented (2D) | [#64](https://github.com/LucasNobrega/Ricardovsky/pull/64) |
| [0030](0030-live-stroke-labelling.md) | Live stroke labelling: hold a key through the stroke | Implemented (calibration pending) | [#63](https://github.com/LucasNobrega/Ricardovsky/pull/63) |
| [0031](0031-learned-stroke-spotter.md) | Learned stroke spotter: a small network on the pose | Implemented (default since 2026-12-22) | [#67](https://github.com/LucasNobrega/Ricardovsky/pull/67) |
| [0032](0032-algorithm-tables.md) | Every algorithm kept and selectable: shared keys, a table per algorithm | Implemented | [#62](https://github.com/LucasNobrega/Ricardovsky/pull/62) |
| [0033](0033-hybrid-stroke-spotter.md) | Hybrid stroke spotter: fusion's when, the net's what | Implemented (step 1; step 2 tried, not kept) | [#70](https://github.com/LucasNobrega/Ricardovsky/pull/70) |
| [0034](0034-pose-stride.md) | Pose on every k-th frame of a fast video | Implemented | #80 |
| [0035](0035-one-person-across-changeovers.md) | One person across changeovers (phase 7, part 2) | Implemented (match test pending) | [#81](https://github.com/LucasNobrega/Ricardovsky/pull/81) |
| [0036](0036-experiment-management.md) | Stroke experiments and model promotion | Implemented (synthetic tests) | — |
| [0037](0037-evaluation-integrity.md) | Reviewed footage and independent recording groups | Implemented (real-data validation pending) | [#89](https://github.com/LucasNobrega/Ricardovsky/pull/89) |
| [0038](0038-analytics.md) | Data science dashboard | Implemented | [#90](https://github.com/LucasNobrega/Ricardovsky/pull/90) |
| [0039](0039-stroke-review-queue.md) | Stroke review queue | Implemented | [#138](https://github.com/LucasNobrega/Ricardovsky/pull/138) |
| [0040](0040-every-second-frame.md) | Measure every second frame of a fast video | Implemented | [#143](https://github.com/LucasNobrega/Ricardovsky/pull/143) |
| [0041](0041-select-the-player.md) | Select the player to track (#112) | Implemented | [#145](https://github.com/LucasNobrega/Ricardovsky/pull/145) |
| [0042](0042-follow-one-player.md) | Follow one player, not the largest person of each frame (#111) | Implemented | [#152](https://github.com/LucasNobrega/Ricardovsky/pull/152) |
| [0043](0043-run-all-steps.md) | Run every step of a video, or of several, in one action | Implemented | [#148](https://github.com/LucasNobrega/Ricardovsky/pull/148) |
| [0044](0044-kaggle-run.md) | Train the racket model on Kaggle with one command | Implemented | [#151](https://github.com/LucasNobrega/Ricardovsky/pull/151) |
| [0045](0045-small-ball-net.md) | A narrower ball network, taught by today's | Implemented | [#155](https://github.com/LucasNobrega/Ricardovsky/pull/155) |
| [0046](0046-frozen-evaluation.md) | The frozen evaluation set | Implemented | [#161](https://github.com/LucasNobrega/Ricardovsky/pull/161) |
| [0047](0047-stroke-failures.md) | Stroke failures by video, player, camera and type | Implemented | [#159](https://github.com/LucasNobrega/Ricardovsky/pull/159) |
