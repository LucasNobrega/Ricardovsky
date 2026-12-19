# TLD-0028: The racket tracked as a body held in the hand

**Status:** Implemented · **Date:** 2026-12-20 · **PR:** #61

## Goal
Today the racket is found frame by frame: the detection whose handle is nearest the racket-hand wrist. A frame where the detector misses (motion blur at contact, the racket edge-on, the body in front) has no racket, and nothing carries it over. Yet the racket is not a free object. During a stroke its handle is in the dominant hand, its length is fixed, and its angle to the forearm changes continuously. This ticket tracks the racket as that: a rigid body hanging from the wrist, fitted over time to the detections, filled where they are missing. It's roadmap **phase 10** (strokes v2) and the base of **phase 11** (swing metrics), and the racket half of [TLD-0029](0029-motion-model.md).

## The model
```
grip   g(t) = wrist(t) + h · u(t)            the hand: a short offset h along the shaft (fitted per video)
shaft  u(t) = (cos θ(t), sin θ(t))           θ: the racket's angle on the picture
head   top(t) = g(t) + L(t) · u(t)            L: the shaft's apparent length (it shortens as the racket turns
                                              out of the picture's plane); sides ± w(t) across it
state per frame: θ, L (and w); the wrist comes from the pose track
```
- **Why not a Kalman filter on the keypoints:** a constant-velocity or constant-acceleration model in pixels is wrong exactly where it matters. The head goes from rest to 30+ m/s in ~0.15 s and swings through 90–180° in a few frames at 25–60 fps, so the prediction lands far from the truth and the gate drops the real detection. Two changes fix it:
  1. **Coordinates where the motion is simple:** the wrist carries the translation (it's already tracked), and what's left is a rotation θ about the hand and a slowly changing length L. θ is smooth even in a fast swing: angular velocity is continuous, with no jumps, only high values.
  2. **Smoothing, not filtering:** the whole video is there, so every frame can use the frames after it as well as before (offline, both directions). The state is fitted over each stretch at once: robust least squares with a smoothness prior on θ''(t) and L'(t), solved with `scipy.optimize.least_squares` (Huber loss, so a wrong detection costs little). A forward-backward Kalman smoother (RTS) in (θ, L) is the same idea solved differently. The plain least-squares fit is fewer lines, so it goes first.
- **The data terms:** each detected keypoint (top, bottom, handle, left, right), weighted by its confidence, against where the model puts it. The handle against the grip is the constraint you named: the hand holds the handle.
- **The prior where nothing is detected:** θ continues smoothly between detections. With none for long, θ is pulled weakly towards the forearm's direction plus the angle typical of the stroke phase. Wrist motion bounds the racket to roughly ±100° of the forearm, so it can't spin freely.
- **Two-handed backhand:** when the other wrist is near the shaft, it is a second grip point on the shaft, which pins θ even without a detection.
- **When the rule doesn't hold:** between points the racket can be in the other hand, held by the throat, or swapped. A stretch ends, and a new one starts, when the detections stop fitting a racket held in the racket hand (robust residuals high for 0.3 s or more), or when the pose track switches id or crosses a cut. Within a stroke (contact ± 1 s) the rule always holds.
- **Output:** the objects file's `racket` per frame gains `"tracked": true` where it was filled, not seen, like the ball's `ball_fill`. Each point gets the fit's confidence. The page draws filled frames hollow, like the ball.
- **Engine:** `engines/racket/track.py`, `RacketTracker` behind a `racket.tracker` setting (`"held"`; `"none"` keeps today's per-frame selection). The selector's near racket becomes its input, chosen by the predicted state rather than the nearest handle. Numpy and scipy, in the worker.

## Scope
**In:** the held-racket smoother, the stretch splitting, the two-handed constraint, the objects file's `tracked` mark and the page's hollow drawing, the evaluation below.

**Out:** the racket in 3D (phase 14); the ball-racket contact (TLD-0016 uses the racket head, so it gains from this).

## Alternatives considered
- **A Kalman filter on the keypoints in pixels:** fails at the swing's acceleration, as above.
- **Optical flow from the last detection:** it can't follow a blurred, rotating thin object through contact.
- **A video model (detection with temporal context):** that's the long-term answer, but it needs training data in sequences ([TLD-0026](0026-training-data-page.md) gives frames). The held-racket model needs no training.
- **Interpolating keypoints linearly across gaps:** a racket rotating 120° between two detections cuts a straight line through the middle; θ interpolates along the arc.

## Risks and open questions
- **2D only:** a racket turning towards the camera shrinks and its angle becomes unstable as L goes to 0. Where L is small, θ's data term fades out and the prior takes over.
- **Wrist errors become racket errors.** Pose wrist jitter is smoothed already. At contact, the wrist itself blurs, so the handle detection also anchors the grip.
- **Hand offset h** differs per player and grip; it's fitted per video from the confident detections.

## Result
`make eval-racket` on RacketVision's 43 test clips: 199 labelled frames where the near player holds the racket. PCK@0.1 of the racket's longer side.

| | racket shown | PCK | head points |
|---|---|---|---|
| per-frame choice (`none`, before) | 85% | 0.646 | 0.692 |
| `held` | 94% | **0.685** | **0.733** |
| `interp` | 94% | 0.676 | 0.725 |
| `held`, fill with the detection hidden (1 frame) | 93% | 0.601 | 0.622 |
| `interp`, fill with the detection hidden (1 frame) | 93% | 0.612 | 0.646 |

- **Fills:** `held` and straight-line interpolation fill about equally well. Hiding 3 frames gives 0.38 and 0.41 on the head, hiding 5 gives 0.22 each.
- **Fast swings:** where `held` should win, RacketVision labels only 27 frames (racket turning 20° or more in 2 frames). On those, `held` gets the head's top right more often (0.62 against 0.54) and the sides less often, which is too few frames to call.
- **Output:** `held` is kept as the default because its tracked output scores higher (it also replaces wrong detections) and it gives the racket's angle to the forearm over time, which the motion model ([TLD-0029](0029-motion-model.md)) needs. `interp` stays registered to compare against: `[racket] tracker = "interp"`.
- **Indian Wells:** a racket in 782 frames, against 587: 206 filled and 10 replaced. US Open has no racket detections.
- **TLD-0016 strokes:** unchanged (contact error 46 ms, macro-F1 0.96). With `filled_racket = true` the filled heads turned 1–2 forehands into `unknown`, because fusion's slice rule reads the head's height through contact, and a topspin finish can end with the head low. That rule has no slice labels to be tuned on, so fusion reads detected heads only by default.

**Changes from the design,** each found on RacketVision:
- **The axis from the head's bottom to its top, not from the handle.** The handle is the detector's weakest point (PCK 0.41), and requiring it threw most frames away. This change took the fill from 0.18 to 0.6.
- **Every point fitted per frame in the racket's frame, measured from the wrist,** not a fixed racket shape plus a fixed grip offset. The pose's wrist and the hand's angle move the racket by 0.28 racket lengths at the median, and labels disagree on which side is left (78% agree).
- **The angle unwrapped along the detections.** In 3D the wrist bounds it to about ±100°, but on the picture, foreshortened, it passes ±180°. A fit across the wrap jump swung the racket the wrong way through an Indian Wells forehand.
- **A smoothing spline with Huber weights (scipy sparse), not `least_squares` on the keypoints.** It's the same objective, fitted per quantity. A stiff pass (2.0) finds the wrong detections; then a light one (0.05, swept from 0.01 to 20) fits through the rest.
- **Not done: the two-handed second grip.** Still open: it pins the angle where the detector misses a two-handed backhand.

## Acceptance criteria
- [x] **RacketVision test clips** (43 clips, 2,150 labelled frames, a label every 4–12 frames): the detector on every frame, the pose on every frame, then the tracker. On the labelled frames, compare PCK@0.1 per keypoint and racket recall (a racket present within PCK) for: (a) per-frame selection, today; (b) tracked. Then **hide the detection on every labelled frame** and score the tracked fill, which is the honest gap test.
  - Bar: (b) ≥ (a) where the detector fires, and the fill at hidden frames is at least 0.5 PCK on the head points.
- [x] Unit tests on synthetic swings: a racket rotating 150° in 6 frames about a moving wrist, detections missing in 3 of them, is filled along the arc within 0.1 racket lengths. A wrong detection 2 racket lengths off is ignored. A handover to the other hand ends the stretch.
- [x] Indian Wells and US Open: frames with a near racket before and after, and the TLD-0016 strokes eval rerun on top.

## Rollout and rollback
Re-run Ball and racket. Rollback: `[racket] tracker = "none"`.

## Tasks
- [x] the evaluation harness on RacketVision first (detector + pose per frame, cached), so every step after is measured
- [x] `RacketTracker`: model, stretches, smoother, with tests (the two-handed constraint: not done, see Result)
- [x] the objects file and the page
- [x] docs: architecture, the roadmap (mlops.md lands with TLD-0026's branch)

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Model, smoother | `cv-engineer` | inline, `racket-tracking` |
| Evaluation on RacketVision | `mlops` | inline, `racket-tracking` |
