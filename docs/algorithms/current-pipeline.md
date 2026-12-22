# Current pipeline

[Algorithm inventory](README.md) · [Proposed reconstruction](motion-reconstruction.md)

The worker produces separate estimates for the court, players and objects. Stroke spotting combines available evidence. Movement and swing analysis read the saved tracks. The arrows below show data dependencies. Court calibration and object tracks are optional for several consumers.

```mermaid
flowchart TD
    V[Video] --> C[Court and camera]
    V --> P[Pose of all detected people]
    P --> S[Choose players and smooth joints]
    C -. court halves .-> S
    V --> B[Ball candidates and flights]
    C -. calibration .-> B
    S --> B
    V --> R[Racket detections]
    S --> H[Select and track held racket]
    R --> H
    S --> T[Stroke spotting]
    B -. hit evidence .-> T
    H -. head path .-> T
    C --> M[Court movement]
    S --> M
    S --> A[Swing analysis]
    H --> A
    T --> A
    L[Manual strokes] --> A
```

## 1. Court and camera

[Line fitting](../../src/ricardovsky/engines/court/line_fit.py) extracts bright lines, groups them into two families and tries both assignments to the court axes. It matches their crossings to the known court, scores projected markings against the image and refines the fit. The result is a series of frame ranges with 14 court keypoints or a missing fit. The worker preserves manually edited shots.

[Geometry](../../src/ricardovsky/domain/geometry.py) interpolates compatible keyframes during a pan. A ground-plane homography maps an ankle or bounce into court metres. Applying that mapping to a ball in flight gives a ground-plane intersection, which can be far from the actual ball position.

The court is symmetric. The fitter uses the lower end as near, or the left end for a nearly horizontal court axis. Side, diagonal, overhead and off-centre synthetic views have regression coverage. Partial lines, occlusion by the net and real side views remain important checks. See [court fitting](../tld/0014-court-geometry.md) and [camera movement](../tld/0021-court-follows-the-camera.md).

## 2. People and body pose

1. [YOLO and BoT-SORT](../../src/ricardovsky/engines/pose/yolo.py) produce boxes, track IDs and 17 COCO joints with confidence. The [pipeline](../../src/ricardovsky/engines/pose/pipeline.py) can sample high-frame-rate video at a stride and maps the samples back to original frame numbers.
2. [Player selection](../../src/ricardovsky/engines/pose/stitch.py) assigns tracks to halves using the median court position of the bottom centre of the box where calibration is available. Without court information the near track considers all candidates. A far track requires a court.
3. In automatic mode, `largest` compares width × height at each sampled frame. Ties favour the previous ID. The older `height` method ranks tracks by accumulated area and follows nearby continuations across ID changes and cuts. Explicit picks take priority under both strategies. Picked tracks are reserved before searching for continuations, including sustained crossfades.
4. [Smoothing](../../src/ricardovsky/engines/pose/smooth.py) splits at ID changes, drops low-confidence points, interpolates short gaps and applies a Savitzky–Golay filter. The optional adaptive variant rejects implausible projected limb extensions and preserves more high-confidence motion during fast swings.
5. [Appearance grouping](../../src/ricardovsky/engines/pose/people.py) uses clothing colour across track segments and keeps simultaneous opponents distinct. When the player is identified in Details, the stroke step can filter out the opponent after a changeover.

**Failure mode.** A bystander passing close to the camera can become the largest person. Check the selected skeleton before diagnosing a missing racket. [Manual picks](../guide.md#choosing-the-player) can correct the track. [#111](https://github.com/LucasNobrega/Ricardovsky/issues/111) tracks wrong-person failures and [#112](https://github.com/LucasNobrega/Ricardovsky/issues/112) covers selection and locking.

## 3. Ball flights and events

[TrackNetV3](../../src/ricardovsky/engines/ball/tracknet.py) reads a background image and four frames to produce a heatmap for the last frame. The [colour detector](../../src/ricardovsky/engines/ball/colour.py) adds round yellow-green candidates on close views. It checks size, predicted position and travel over multiple frames, resets at cuts and keeps TrackNet's confidence where both detectors agree. For a slow approach with little movement across the image, a sustained track followed by a sharp reversal can also qualify. Set `ball.colour = false` to disable it. Candidate association and gap filling are separate decisions.

| Stage | Current behaviour | Optional alternative |
|---|---|---|
| Association | `nearest` suppresses stationary spots and favours a reachable candidate near the previous pick. Court coordinates help reject stationary balls during pans. | [Kalman association](../../src/ricardovsky/engines/ball/kalman.py) can use a [3D extended Kalman filter](../../src/ricardovsky/engines/ball/ekf.py) with camera calibration and a 2D fallback. Predictions guide selection. The picker emits measurements only. |
| Flight fitting | `quadratic` fits image coordinates over time, rejects outliers and fills short gaps within a flight. | `ballistic` uses local curvature with the gap endpoints fixed to observations. |
| Event classification | A transition in reach of the near player is a hit. Otherwise use the court bounds with a margin, or the change in vertical image velocity when calibration is unavailable. | — |

[Ball tracking](../../src/ricardovsky/engines/ball/track.py) separates flights at cuts and events. It also derives intervals for skipping dead time. A calibrated state used for association does not establish accurate ball height, net clearance or serve speed.

## 4. Racket and dominant wrist

[Full-frame YOLO](../../src/ricardovsky/engines/racket/yolo.py) detects the head tip, head base, handle butt and two head sides. [Guided detection](../../src/ricardovsky/engines/racket/guided.py) uses wrist-centred crops scaled by arm and torso size, translates points back into source pixels and can retry on the full frame.

The wrist selector checks handle proximity in forearm lengths, with a torso-based lower bound when the arm points towards the camera. The configured dominant hand wins. Otherwise detections vote once across the clip before the [worker](../../src/ricardovsky/worker/steps.py) selects again using that hand.

The [held tracker](../../src/ricardovsky/engines/racket/track.py) fits the shaft angle relative to the forearm, log apparent length and keypoint offsets in racket coordinates. A stiffer fit first identifies inconsistent detections. The fit uses both earlier and later frames. The alternatives are straight-line interpolation and keeping detections alone. **All three attach the displayed handle to the dominant wrist.** The detector's original butt and box remain available as `handle_estimate` and `box_estimate` for labelling.

| Racket output | Overlay | Interpretation |
|---|---|---|
| `tracked: false` | Solid | Detector observation with wrist attachment |
| `tracked: true` without `inferred` | Dashed | Short fitted gap or replaced outlier |
| `inferred: true` | Dotted with estimate badge | Longer projection based on arm motion and nearby observations. Excluded from label suggestions, fusion head cues and swing measurements. |
| Missing | No racket | Insufficient support |

With the built-in settings, longer projections need at least three anchors in a continuous arm track. They can span up to five seconds between observations and up to 0.75 seconds beyond them. A short bracketed wrist absence can use the elbow-relative offset. Cuts and player switches stop the projection.

On [Murray's forehand](https://github.com/LucasNobrega/Ricardovsky/pull/109) the overlay covered 1,784 of 1,788 main-scene frames, including 588 longer estimates. Coverage counts visible overlays. The [proposed benchmark](reconstruction-benchmark.md) measures where the racket actually was.

## 5. Strokes and movement

| Spotter | What determines the stroke |
|---|---|
| [Rules](../../src/ricardovsky/engines/strokes/rules.py) | Relative speed peaks of the dominant wrist and measured racket head, body-relative position and ball reversals near the head |
| [Fusion](../../src/ricardovsky/engines/strokes/fusion.py) | Rules augmented with ball turns near the racket, contact side and head path. Missing cues fall back individually. Filled rackets are disabled by default for head cues. |
| [Learned](../../src/ricardovsky/engines/strokes/learned.py) | A temporal convolutional network labels frames and groups runs into intervals. Fusion cues refine contact timing. |
| Hybrid | Fusion proposes strokes and the temporal network assigns type. See the [design decision](../tld/0033-hybrid-stroke-spotter.md). |

[Swing detection](../../src/ricardovsky/engines/strokes/swing.py) subtracts hip motion, collapses repeated samples and measures excursion in torso lengths. The wrist and racket head can each propose a swing. Overlapping proposals count once. The rules and fusion spotters use the motion around a peak to define the classification window. Playback FPS converts frame indices to output times. The optional learned and hybrid networks retain their training cadence.

Front views reverse the expected horizontal wrist separation for a forehand. The Federer regression uses `Roger-Federer-forehand-slow-motion-HD-1080p-FullHD_001_1080p.mp4` to check a front-view forehand at frame 361 and the short outgoing flight through frame 364.

The [Ferrer regression](../../tests/test_slow_motion.py) runs in CI with compressed colour masks, pose joints and measured racket points from `D-Ferrer-Backhand-in-Slow-Motion_001_1080p.mp4`. It checks ball coverage and position, a single backhand and contact within three frames of frame 162 at multiple playback rates and with repeated frames. Run `make test-ferrer` with the original video, saved pose and model weights to check the full ball and racket detectors without replacing library results.

The worker filters predictions by court half and available player identity, then writes an automatic stroke set. Manual labels remain separate. See [evaluation integrity](../tld/0037-evaluation-integrity.md) for reviewed ranges and train, validation and test groups.

[Movement](../../src/ricardovsky/domain/movement.py) projects feet onto the court for distance, speed and coverage. Split-step width can also use hip widths without calibration. [Motion](../../src/ricardovsky/domain/motion.py) mirrors left-handed play, uses an upward image axis and estimates angles, angular velocities, sequencing and stroke phases. Racket lag is the shaft angle relative to the forearm. It is distinct from anatomical wrist rotation. Head speed uses an assumed 0.33 m head length for scale. Perspective and unknown slow-motion factors limit its interpretation.

See [model results](../results.md) for measured performance, [the motion model](../tld/0029-motion-model.md) for definitions and [system architecture](../architecture.md#pipeline) for storage and worker boundaries.
