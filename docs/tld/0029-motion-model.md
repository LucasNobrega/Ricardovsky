# TLD-0029: The motion model, strokes as movement of a body chain

**Status:** Implemented (2D; the real-stroke criteria unmet, see Results) · **Date:** 2026-12-20 · **PR:** [#64](https://github.com/LucasNobrega/Ricardovsky/pull/64)

## Goal
Most of the analysis so far reads points in frames: the wrist's peak speed, the wrists' gap at one frame, a height change between two frames. A stroke is movement, though: the legs push, the hips turn, then the trunk, the arm and the racket, each one peaking after the one before (the kinetic chain). This ticket gives the pipeline a **motion model**: the player as a chain of segments with angles over time, their angular velocities, and the phases of each stroke found from that motion. Every biomechanics measure in the roadmap reads from it. It's roadmap **phase 11** (swing metrics), built on the racket held in the hand ([TLD-0028](0028-racket-tracking.md)), and ready to take 3D in **phase 14**.

## What we can and can't measure
- **Kinematics** (positions, angles, velocities, timing) we can measure: from one camera in 2D now, better in 3D later.
- **Kinetics** (forces, torques, power) we can't: they need segment masses, 3D and ground forces. "Mechanics" here means kinematics, and the reports say so.
- **The view decides what 2D shows:** a camera behind the player sees side-to-side and up-down motion well, but a rotation about the vertical axis (hips, shoulders) only as the shoulder line getting shorter. So hip and trunk rotation are 2D proxies with a stated error, until phase 14 lifts the body to 3D.

## Design
```
pose (smooth) ──┐
racket (TLD-0028)┼─> MotionModel(video) ──> per frame: segment angles, angular velocities
ball, court ─────┘                     └─> per stroke: phases, sequencing, metrics
```
**Segments** (2D, the image plane, mirrored for a left-hander as in the stroke rules):

| Segment | From | Angle read |
|---|---|---|
| pelvis | hip to hip | tilt; rotation proxy = hip width / its standing width |
| trunk | shoulder midpoint to hip midpoint, shoulder to shoulder | lean; rotation proxy = shoulder width / its standing width; hip-shoulder separation = the two proxies' difference |
| upper arm, forearm | shoulder to elbow to wrist | elbow angle; arm elevation |
| racket | grip to head (TLD-0028) | θ; lag = the angle between forearm and racket |

**Motion:** each angle as a time series, unwrapped, smoothed and differentiated with the Savitzky-Golay filter the pose smoother already uses (a derivative of noisy points must be smoothed first, or it's noise). Speeds are angular (deg/s). The racket head's linear speed is in m/s, scaled by the racket's own length: the longest the shaft appears in the video is ~0.685 m at the player's depth. That makes the scale court-free, and the court's metres act as a cross-check.

**Phases of a stroke** come from the racket's angular velocity, not from a fixed window:
- unit turn / backswing: the racket turns back, θ' with the backswing sign;
- forward swing: θ' reverses;
- contact: TLD-0016's ball-racket contact, or the peak of the head speed;
- follow-through end: the head slows below a threshold.

The split step stays from the hips (v1).

**Per-stroke measures**, all functions of the series above:
- **sequencing:** the time of each segment's peak angular velocity (pelvis, trunk, elbow, racket) relative to contact, and whether they come proximal to distal;
- **racket head speed at contact,** and the swing path: the head's direction over contact ± 0.05 s, low to high in degrees;
- **racket drop:** the head's lowest point below the wrist before the forward swing, in racket lengths;
- **lag:** the forearm-racket angle at the start of the forward swing and at contact (a "wrist flexibility" measure);
- **contact point:** the head or ball against the hips, in racket lengths, forward and to the side;
- **finish:** where the racket ends relative to the shoulders.

**Where it lives:** `domain/motion.py`, numpy only, like `movement.py`. `GET /api/stroke-sets/{id}/motion` computes it on request from the pose and objects files, as the movement endpoint does, so a corrected stroke shows at once. No new table. The Labelling page's stroke panel shows the measures and, for the selected stroke, a small timeline of each segment's angular velocity with the peaks marked: the kinetic chain drawn.

## Alternatives considered
- **Joint angles in single frames** (today's approach, extended): misses timing, which is what separates strokes of the same shape.
- **A 3D body first:** that's the long-term answer (phase 14), but every measure above is defined on angle series, so the 2D model is where 3D plugs in later without changing the measures.
- **A learned stroke-quality score:** that needs labelled quality, which we don't have. The measures are interpretable and coach-shaped; a learned score can read them later.

## Risks and open questions
- **Frame rate:** at 25 fps a racket at 30 m/s moves ~1.2 m per frame. Peaks between frames are found by fitting a parabola through the 3 samples around them, and the eval compares a 60 fps video with itself subsampled to 25 fps.
- **Rotation proxies need a reference width** (the player square to the camera). It's taken per video as the 95th percentile of the width while standing, and reported as a proxy.
- **Ground truth:** there's no motion capture. The checks are physics ranges from the literature (pro forehand head speed at contact ~25–45 m/s; serve ~35–50 m/s), proximal-to-distal order on pro strokes in the large majority, repeatability across a player's strokes of one type, and the frame-rate test above.

## Changes made while building it
- **The scale is the racket's head, not the whole racket:** tip to head base (0.33 m), the detector's two surest points; the handle is its weakest. Its longest (95th percentile) over the stroke and 0.5 s around it is the head at the player's depth.
- **Savitzky-Golay window 0.1 s,** not the pose smoother's: wider flattens the racket's peak (a 0.15 s window read a synthetic peak 6 % low).
- **numpy only:** the API's env has no scipy, so `savgol()` is a dozen lines of least squares.
- **Contact without a label** (live strokes, TLD-0030): the head's peak speed, else the racket wrist's.
- **Proximal to distal over the segments seen** (at least 3), so strokes without a racket still get an order (pelvis, trunk, elbow).
- **Contact point and finish are [out, up]:** forward is depth, which a camera behind the player doesn't see.

## Results
Evaluated on the best manual set of each video with a pose: Indian Wells (17, contacts labelled), US Open serves (17), Ferrer (176, labelled live with no contact). The racket is the objects file's detections, re-tracked with the held tracker; only Indian Wells has an objects file, as the Ferrer objects run was cancelled.

| video | type | n | head speed at contact, median | in the published range | proximal to distal | racket at contact |
|---|---|---|---|---|---|---|
| Indian Wells | forehand | 8 | 3.5 m/s | 0/3 | 1/8 | 3/8 |
| Indian Wells | backhand | 9 | 7.3 m/s | 0/4 | 2/9 | 4/9 |
| US Open | serve | 17 | — | — | 10/17 | 0/17 |
| Ferrer | forehand | 106 | — | — | 53/106 | 0/106 |
| Ferrer | backhand | 66 | — | — | 23/66 | 0/66 |
| Ferrer | BH slice | 4 | — | — | 0/4 | 0/4 |

Pairwise, over all 210 strokes: pelvis before trunk 128/210, trunk before elbow 164/210, elbow before racket 4/16.

- **Head speed is a lower bound, not a speed:** from behind, the head's motion at contact is mostly towards the net, along the camera's axis, and the picture doesn't see it. 3–15 m/s against 25–45 published. This criterion can't be met in 2D from this view, so the page says "in the picture" and the number is kept for comparing strokes with each other.
- **The racket's angular peak comes early** (median 0.29 s before contact): its angle on the picture spins fastest when it points at the camera, foreshortened, not when it turns fastest. The same holds for the arm.
- **Pelvis and trunk:** `arccos` of a width amplifies noise near square-on, so their peaks are noisy and often within a frame of each other.
- **What it takes:** the body in 3D (phase 14), the step after the camera-angle test. The measures are defined on angle series, so they read 3D angles unchanged.
- **Frame rate:** the synthetic 60 fps vs 25 fps test passes (head speed within 15 %, peaks within 20 ms). There's no 60 fps video with labelled strokes and a racket yet (Nadal's live set is empty).

## Acceptance criteria
- [x] Unit tests (`tests/test_motion.py`): a synthetic arm and racket rotating with known angular velocities give the right angles, velocities (within 5 %), peak order and head speed. A left-hander's mirror gives the same measures.
- [ ] **Unmet, see Results.** On the labelled strokes (Indian Wells, US Open; Nadal once labelled): head speed at contact within the published ranges for at least 80 % of the strokes, and proximal-to-distal order in at least 70 %. A table per stroke type goes in the PR.
- [x] Frame rate, synthetic only (no 60 fps video is labelled yet): a 60 fps video and its 25 fps subsample give head speeds within 15 % and peak times within 20 ms.

## Rollout and rollback
It's new and read-only: the endpoint and the panel. To roll back, revert.

## Tasks
- [x] `domain/motion.py`: segments, angle series, derivatives, peaks with sub-frame timing, with tests
- [x] phases from the racket's motion; the per-stroke measures, with tests
- [x] the endpoint, and the Motion panel's measures and chain chart (under the court map)
- [x] the evaluation, docs, the roadmap (phase 11)

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Segments, derivatives, phases | `cv-engineer` | inline, `motion-model` |
| Measures, their meaning | `mentor` (biomechanics) | inline, `motion-model` |
| Chain timeline on the page | `ui-ux-designer` | inline, `motion-model` |
