# Current pipeline

[Algorithm inventory](README.md) · [Proposed reconstruction](motion-reconstruction.md)

The worker produces separate estimates for the court, players and objects. Stroke spotting combines available evidence. Movement and swing analysis read the saved tracks. The arrows below show data dependencies. Court calibration and object tracks are optional for several consumers.

```mermaid
flowchart TD
    V[Video] --> C[Court and camera]
    V --> P[Pose of all detected people]
    P --> S[Choose players]
    C -. court halves .-> S
    V --> B[Ball candidates]
    C -. calibration .-> B
    S --> B
    V --> R[Racket detections]
    S --> H[Select racket]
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

## Detection baseline

New worker jobs default to `pipeline = "baseline"` under `[worker]`. Restart the worker after changing this setting. Run **Body pose**, then **Ball and racket**, then **Strokes** for a consistent comparison. Old files keep their original results until each step runs again. Reprocessing replaces generated pose and object files, so save copies before comparing runs.

A video at 50 or 60 fps is measured on every second frame (`[pose] max_fps`, 0 for every frame). The frames between are straight lines between two measurements and are marked as estimates in the files ([TLD-0040](../tld/0040-every-second-frame.md)).

* **Body pose** runs YOLO on each measured frame. The largest box per court half wins independently. Explicit player picks use tracker IDs to maintain identity. Neither path smooths joints. The field `smooth` contains the confidence-filtered measurements and the estimates between them, `raw` the measurements only. The pose file also stores per-frame `detections` with boxes and joint confidences before player selection.
* **Ball** selects the highest-confidence candidate per frame. Colour and shape checks run on each image independently. TrackNet itself still consumes a frame sequence and background. Flight fitting, event classification and rally skipping are disabled.
* **Racket** uses wrist proximity for player association only. A missing match leaves a gap. The objects file stores all pre-selection candidates under `raw.ball` and `raw.racket`. The selected measurements remain available as `ball` and `racket`.
* **Review** on the Strokes page with **Raw detections**. Choose **Both** to see all candidate poses above the joint confidence threshold. Older files can only show measurements they retained.

The [worker strategies](../../src/ricardovsky/worker/pipelines.py) select registered implementations at startup. Set `pipeline = "motion"` for the original algorithms, including temporal colour filtering and wrist attachment. The raw overlay always shows the physical handle when available.

| Role | Baseline | Motion defaults |
|---|---|---|
| Pose estimation, selection, smoothing | `yolo_frame`, `frame`, `measured` | `yolo`, `largest`, `savitzky_golay` |
| Ball detection, selection, tracking | `tracknet_frame`, `confidence`, `measured` | `tracknet_v3`, `nearest`, `quadratic` |
| Racket tracking | `measured` | `held` |

The baseline fixes these roles and preserves model settings. The motion strategy follows the configured engine choices. Both use the selected racket detector, selector and validator. Set `validator = "off"` under `[racket]` to skip diagnostics. The following sections detail the motion strategy.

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

The wrist selector checks handle proximity in forearm lengths, with a torso-based lower bound when the arm points towards the camera. The configured dominant hand wins. In motion mode when handedness is unknown, detections vote once across the clip before the [worker](../../src/ricardovsky/worker/steps.py) selects again using that hand.

### Hands and grip contacts

Run `make hands` once in the worker environment to install MediaPipe and cache verified model weights. The installer retains the worker's OpenCV wheel. Set `hands = false` under `[pose]` to skip the extra pass over the video. `hand_net = "cuda"` runs MediaPipe's two networks on the graphics card, in batches ([hand_net.py](../../src/ricardovsky/engines/pose/hand_net.py)). `"mediapipe"` runs its own package on the CPU, which is also the fallback when CUDA fails. Run **Body pose**, **Ball and racket**, then **Strokes** to populate all three stages.

The [hand detector](../../src/ricardovsky/engines/pose/grip.py) works on independent wrist crops of the selected near player. It associates each detected hand with a body wrist, rejecting distant, ambiguous and duplicate matches. It averages the four finger-base knuckles into a hand centre in source pixels. The optional pose arrays `hands.left` and `hands.right` contain a point or null for each frame. The skeleton draws each observed centre connected to the wrist. COCO-17 is unchanged.

A ring on the racket marks the estimated contact point for that hand. The objects file stores `racket[f].grips` only for hands near the lower portion of a measured shaft. Projecting the hand onto the handle leaves both the original knuckles and physical butt intact. A ring indicates geometric agreement in the image. Occlusion, crossing hands and small players can leave gaps.

The [held tracker](../../src/ricardovsky/engines/racket/track.py) fits the shaft angle relative to the forearm, log apparent length and keypoint offsets in racket coordinates. A stiffer fit first identifies inconsistent detections. The fit uses both earlier and later frames. The alternatives are straight-line interpolation and keeping detections alone. The motion strategy keeps the original grip attachment. Its `handle_estimate` preserves the physical butt for raw playback and geometry validation.

[Geometry validation](../../src/ricardovsky/engines/racket/geometry.py) records status, issues and the base distance from the shaft axis. The base must project between the endpoints, within the larger of two pixels and 6% of shaft length from the axis. Head sides should straddle the shaft. Their connecting line should cross the shaft between the tip and base. Perspective can place either side beyond that span. Low-confidence or missing points can leave the check inconclusive. These heuristic checks flag measurements for review and preserve the original coordinates.

| Racket output | Overlay | Interpretation |
|---|---|---|
| `tracked: false` | Solid | Detector observation |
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
| [Learned](../../src/ricardovsky/engines/strokes/learned.py) | A temporal convolutional network labels frames and groups runs into intervals. The ball's turn sets the contact, else the wrist speed weighed by the network's confidence. **The default.** Without a promoted model it falls back to fusion. |
| Hybrid | Fusion proposes strokes and the temporal network assigns type. See the [design decision](../tld/0033-hybrid-stroke-spotter.md). |

[Swing detection](../../src/ricardovsky/engines/strokes/swing.py) subtracts hip motion, collapses repeated samples and measures excursion in torso lengths. The wrist and racket head can each propose a swing. Overlapping proposals count once. The rules and fusion spotters use the motion around a peak to define the classification window. Playback FPS converts frame indices to output times. The optional learned and hybrid networks retain their training cadence.

[Player-relative classification](../../src/ricardovsky/engines/strokes/relative.py) runs in rules and fusion by default. Set `player_relative = false` under `[strokes]` to compare the old wrist-spread rule. Declared handedness wins. With no declaration the worker uses left when at least three single-hand grip observations favour it by at least three to one. Otherwise it retains the right-hand default.

At contact, the classifier measures which side of the torso the stroke occupies. It uses the recorded front or rear view when available. Otherwise the order of hips, shoulders and finally eyes determines orientation. A two-hand grip or close wrists suggest a backhand. An unresolved profile yields unknown. Fusion can use ball contact, and both strategies consider grip, wrist and measured head position. Trained networks retain their own class predictions.

The Federer regression uses `Roger-Federer-forehand-slow-motion-HD-1080p-FullHD_001_1080p.mp4` to check a front-view forehand at frame 361 and the short outgoing flight through frame 364.

The [Ferrer regression](../../tests/test_slow_motion.py) runs in CI with compressed colour masks, pose joints and measured racket points from `D-Ferrer-Backhand-in-Slow-Motion_001_1080p.mp4`. It checks ball coverage and position, a single backhand and contact within three frames of frame 162 at multiple playback rates and with repeated frames. Run `make test-ferrer` with the original video, saved pose and model weights to check the full ball and racket detectors without replacing library results.

The worker filters predictions by court half and available player identity, then writes an automatic stroke set. Manual labels remain separate. See [evaluation integrity](../tld/0037-evaluation-integrity.md) for reviewed ranges and train, validation and test groups.

[Movement](../../src/ricardovsky/domain/movement.py) projects feet onto the court for distance, speed and coverage. Split-step width can also use hip widths without calibration. [Motion](../../src/ricardovsky/domain/motion.py) mirrors left-handed play, uses an upward image axis and estimates angles, angular velocities, sequencing and stroke phases. Racket lag is the shaft angle relative to the forearm. It is distinct from anatomical wrist rotation. Head speed uses an assumed 0.33 m head length for scale. Perspective and unknown slow-motion factors limit its interpretation.

See [model results](../results.md) for measured performance, [the motion model](../tld/0029-motion-model.md) for definitions and [system architecture](../architecture.md#pipeline) for storage and worker boundaries.
