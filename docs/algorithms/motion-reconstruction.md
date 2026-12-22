# Motion reconstruction from an articulated player model

**Design and offline experiments · 22 December 2026.** Joint fitting is opt-in. The [current tracker](current-pipeline.md#4-racket-and-dominant-wrist) remains the baseline. The first experiment keeps the racket on the dominant wrist. The optional [hand detector](current-pipeline.md#hands-and-grip-contacts) measures grip contacts independently. Motion attachment remains deferred.

## Implementation tickets

[Optional second-pass experiments](motion-cues.md) implement #121–123. Real-player phase validation still needs reviewed training and validation groups.

[#114](https://github.com/LucasNobrega/Ricardovsky/issues/114) tracks the work and dependencies. The observation cache and arm model feed the [offline comparison](reconstruction-benchmark.md). The joint solver (#118) and shared racket template (#120) run alongside the baseline. The [development results](../results.md#offline-racket-reconstruction) support keeping `held`. The validation portion of #119 needs independent recordings from #53.

| Stage | Work | Depends on |
|---|---|---|
| P0 | [#115](https://github.com/LucasNobrega/Ricardovsky/issues/115) Cache observations for reproducible replay | Existing detector and pose outputs |
| P0 | [#116](https://github.com/LucasNobrega/Ricardovsky/issues/116) Benchmark isolated gaps of 3, 5, 10 and 15 frames | #115 |
| P0 | [#117](https://github.com/LucasNobrega/Ricardovsky/issues/117) Model the shoulder, elbow, wrist and racket in 2D | Existing COCO and racket conventions |
| P0 | [#118](https://github.com/LucasNobrega/Ricardovsky/issues/118) Fit the arm and racket across a shot | #115 and #117 |
| P0 | [#119](https://github.com/LucasNobrega/Ricardovsky/issues/119) Compare against `held` and decide on rollout | #116 and #118 |
| P1 | [#120](https://github.com/LucasNobrega/Ricardovsky/issues/120) Rigid racket shape, [#121](https://github.com/LucasNobrega/Ricardovsky/issues/121) supporting arm, [#122](https://github.com/LucasNobrega/Ricardovsky/issues/122) contact evidence | #118, tested separately |
| P1 | [#110](https://github.com/LucasNobrega/Ricardovsky/issues/110) Hand landmarks and grip attachment | Detection available, motion attachment deferred |
| P2 | [#123](https://github.com/LucasNobrega/Ricardovsky/issues/123) Stroke-phase priors and [#124](https://github.com/LucasNobrega/Ricardovsky/issues/124) monocular 3D | #119, separate experiments |
| P3 | [#125](https://github.com/LucasNobrega/Ricardovsky/issues/125) Synchronised multi-view reconstruction | #124 |

### Offline arm model

[ArmState](../../src/ricardovsky/engines/racket/arm.py) implements the planar geometry for #117. Pass source-pixel arrays of shape `(samples, 17, 2)` and `(samples, 5, 2)` to `ArmState.observe`, using NaN for missing coordinates. Supply the physical handle butt when available. `measured_butt` retains it even when the tip disappears. The pose and racket arrays must refer to the same samples.

`forward()` returns the three arm joints and five racket points. The wrist is the pivot. The relative racket turn uses the wrist-to-tip direction, which can differ from the head-base-to-tip shaft angle used in scoring. `angular_motion` takes video timestamps in seconds and sample indices for the first frame after each cut or player change. It differentiates each angle only within continuous, finite runs. The model can reproduce observed geometry. Estimating missing geometry belongs to #118.

### Full-body model

[body.py](../../src/ricardovsky/engines/racket/body.py) fits the pelvis, trunk, both arms, both legs and the racket in one solve per shot. It is offline and opt-in, as `body` in the [racket comparison](reconstruction-benchmark.md) and through `make benchmark-body`.

- **Root.** The pelvis, midway between the hips. The trunk runs from it to the midpoint of the shoulders.
- **Shoulder and hip lines.** Stored as components along and across the trunk. A player turning side-on passes through zero width with no undefined angle.
- **Limbs.** Upper arms and thighs turn relative to the trunk. Forearms, shins and the racket turn relative to the link before them. Trunk rotation therefore carries every limb.
- **Evidence.** Raw joints and the racket tip, weighted by confidence. Projected lengths may change, at a cost. There is no left-right symmetry or fixed bone length.
- **Limits.** A joint is unavailable before its first and after its last observation in a shot. The fit stops at cuts, player changes and frames with no shoulder or hip. Feet have no ground contact, so a planted foot can slide. Depth is not modelled.

[Results](../results.md#full-body-fit): hidden joints are recovered better than by a straight line. The racket is not.

## The question

Suppose the racket disappears for six frames during acceleration. Before the gap we can see the shaft and both edges of the head. During the gap we can still see the shoulder, elbow and wrist. After the gap the racket reappears at a different angle. Which trajectory best explains all three pieces of evidence, and how uncertain is the tip position at contact?

The held tracker already uses observations from both directions. The proposed change is to **fit the arm and racket together**, allowing uncertain body measurements to move within the evidence. A wrist error currently moves the racket pivot directly. A joint fit could use reliable neighbouring joints and visible racket geometry to correct that error.

## Where the engine would sit

```mermaid
flowchart TD
    P[Selected body observations] --> W
    R[Raw racket detections] --> W
    C[Camera and court estimates] -. when available .-> W
    B[Ball observations] -. contact evidence .-> W
    A[Audio transients] -. optional timing .-> W
    K[Articulated body and racket model] --> W
    S[Learned stroke phase prior] -. later experiment .-> W
    W[Offline trajectory optimisation per continuous shot]
    W --> X[Joint and racket trajectories]
    W --> Q[Uncertainty and observation provenance]
    X --> D[Replay, stroke spotting and movement analysis]
    Q --> D
```

Start with a separate offline experiment using cached detections. Preserve source measurements, manual annotations and current outputs. Use the current fit for initialisation and comparison. A smoothed track and its source detections share evidence, so counting both as independent measurements would give them too much weight.

## 1. Model the links and axes

```mermaid
flowchart TD
    P[Pelvis] --> T[Trunk]
    T --> S[Dominant shoulder] --> E[Elbow] --> W[Wrist]
    W -->|Initial pivot| R[Racket handle]
    W -. later .-> H[Hand and knuckles] -. grip .-> R
    R --> F[Rigid racket head]
    T --> S2[Other shoulder] --> E2[Elbow] --> W2[Wrist]
    W2 -. two-handed grip .-> R
    P --> L[Left hip] --> LK[Knee] --> LF[Ankle and foot]
    P --> G[Right hip] --> RK[Knee] --> RF[Ankle and foot]
```

| Link | Single-camera starting point | Later constraints and limits |
|---|---|---|
| Pelvis and trunk | Hip and shoulder midpoints, torso scale and apparent orientation | Model relative trunk rotation and translation. A narrow shoulder projection can have several 3D explanations. |
| Shoulder and upper arm | Shoulder position, upper-arm direction and projected length | Multi-axis shoulder rotation. Estimate physical segment lengths per player when scale is available. |
| Elbow and forearm | Relative elbow angle and elbow-to-wrist vector | Elbow flexion and extension, with forearm pronation and supination as a distinct rotation. Two endpoints alone cannot resolve roll about the forearm. |
| Wrist and hand | Use the wrist as pivot and estimate racket angle relative to the forearm | Model wrist flexion, extension and deviation when hand observations support them. Keep the grip centre separate from the handle butt. |
| Racket | One shaft direction, apparent length and head geometry shared by all five keypoints | Project a rigid racket template, allowing perspective, foreshortening and an edge-on head. |
| Legs and feet | Hip, knee and ankle in the [full-body fit](#full-body-model) | Use court calibration for support and ground contact. Allow steps, sliding and airborne phases. |

Physical link lengths are approximately constant within a clip. Their image projections can shorten drastically as the arm turns towards the camera. Use soft penalties on implausible changes in projected length. A fixed pixel-length constraint would make valid swings impossible.

## 2. Estimate a trajectory

For the first experiment, represent each frame by a shoulder position, two projected arm lengths, an upper-arm angle, a relative elbow angle, a relative racket angle and apparent racket dimensions. Derive connected points by forward kinematics. For a direction vector `u(a) = (cos a, sin a)`, the initial planar model is

```text
elbow   = shoulder + upper_length   × u(upper_angle)
wrist   = elbow    + forearm_length × u(upper_angle + elbow_turn)
pivot   = wrist
tip     = pivot    + racket_length  × u(upper_angle + elbow_turn + racket_turn)
```

Here the elbow turn is zero for aligned links. Use source pixels and frame timestamps, document the angle convention and unwrap angles within each continuous segment. Derive linear and angular velocities and accelerations using the actual time between samples. Unknown slow-motion factors restrict rates to video time. Estimate uncertainty alongside the trajectory.

**Solver choice.** Start with robust nonlinear least squares over the full shot or overlapping windows. A factor graph describes which observations and constraints connect which frames. An extended or unscented Kalman filter is a candidate for prediction and online playback. Compare it with the offline solution before adding a second implementation.

| Term in the fit | Evidence or constraint | When to weaken it |
|---|---|---|
| Reprojection | Predicted joints and racket points should agree with visible observations. | Low confidence, blur, occlusion or a likely misassociation |
| Articulation | Connected joints, plausible reach and slowly varying scale | Foreshortening or uncertain camera motion |
| Temporal motion | Penalise abrupt unexplained changes in velocity and angular velocity. | Fast acceleration and impact. Avoid flattening the speed peak. |
| Grip and shape | A common pivot and a coherent racket head | Missing wrist, suspected handover or an edge-on racket |
| Phase and contact | Optional stroke, ball and audio evidence | Ambiguous phase, practice swing, camera cut or multiple possible hits |

Scale residuals by measurement uncertainty and use robust losses for outliers. Tune weights on development clips. Preserve high-confidence observations and report any large corrections. Split at cuts, identity switches and unresolved changes of player. If neither side of a gap constrains orientation, return an uncertain estimate or leave the head missing. A wrist position alone permits many shaft angles.

## 3. Learn tennis-specific motion

Use preparation → backswing → racket drop → acceleration → contact → follow-through → recovery as a starting vocabulary. Allow phases to shorten, overlap or disappear. Learn distributions over relative angles, speeds and phase durations from reviewed examples. An interval label alone does not identify every phase boundary.

| Stroke | Candidate evidence |
|---|---|
| Forehand | Trunk turn, racket lag and forward acceleration |
| Two-handed backhand | Supporting hand near the same handle and coordinated arm motion |
| One-handed backhand | Arm extension and shoulder turn with a free supporting hand |
| Serve | Toss, trophy position, drop and upward acceleration |
| Volley | Short preparation and compact forward movement |
| Slice | Head path and face orientation where observable |

Start with a fit independent of stroke type. Then test a second pass with a weak phase prior. Compare against the first pass on unseen players, including unusual technique and misclassified strokes. A type predicted from the reconstructed motion cannot serve as independent confirmation of that reconstruction.

## 4. Add contact and hand evidence

- **Hand.** Estimate landmarks in wrist crops, associate them with the correct player and side, and infer a grip near the knuckles. Keep wrist fallback, the physical handle butt and a separate confidence for the hand. Test crossed wrists on backhands. See [#110](https://github.com/LucasNobrega/Ricardovsky/issues/110).
- **Supporting hand.** On a likely two-handed stroke, constrain the second grip to a plausible position along the handle. Release the constraint when the hands separate. A nearby tossing hand alone is insufficient.
- **Ball and audio.** Compare incoming and outgoing flights, proximity to the projected string bed and a synchronised impact sound over a short time window. Treat contact time as uncertain. Allow a no-contact outcome for practice swings and missed balls. Projected overlap alone cannot prove 3D contact.
- **Depth.** Later, fit a monocular 3D skeleton with explicit ambiguity estimates. Synchronised, calibrated views can provide independent rays for triangulation. Validate depth before using a reconstructed player for alternate-view replay, reference comparisons or coaching.

## 5. Deliver in stages

| Priority | Experiment | Decision |
|---|---|---|
| P0 | Dominant shoulder → elbow → wrist → racket, angular state and confidence-weighted offline fitting | Run the [masked swing benchmark](reconstruction-benchmark.md) against `held`. Keep the wrist pivot. |
| P1 | Test rigid racket geometry, two-handed support, hand landmarks and ball contact separately | Keep each constraint only if it improves its target cases without damaging clean observations. |
| P2 | Learned stroke-phase priors and monocular 3D as separate experiments | Check generalisation across players and angles. Quantify depth ambiguity. |
| P3 | Synchronised multi-camera optimisation | Validate against independent views and known geometry before reporting physical measurements. |

**Proposed output.** For each frame store the source frame and track IDs, fitted joint and racket coordinates, angles, rates, uncertainty and the evidence used. Distinguish observed, corrected, interpolated, projected and unavailable values per point. Keep these outputs separate from labels. Replay can show uncertain estimates while scoring and coaching suppress unsupported measurements.
