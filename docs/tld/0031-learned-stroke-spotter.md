# TLD-0031: Learned stroke spotter

**Status:** Implemented (`fusion` stays the default: `learned` loses at 210 strokes) · **Date:** 2026-12-20 · **PR:** [#67](https://github.com/LucasNobrega/Ricardovsky/pull/67)

## Goal
Roadmap phase 10 (strokes v2, "learning from corrections"). A small neural network that reads the near player's pose over time and says, for every frame, whether a stroke is happening and which one. It replaces the hand-made rules for *which stroke and when*, and keeps the ball's turn ([TLD-0016](0016-strokes-v2-fusion.md)) for the exact contact.

The rules were tuned on 2 videos and 33 labelled contacts. That is too few to know how they fare on a new player, camera or frame rate, and rules like these usually break there. A model trained on many players can generalise where the rules can't, and its errors can be measured. The training data comes from live labelling ([TLD-0030](0030-live-stroke-labelling.md)).

It is not the answer for mechanics. A stroke network says *what* and *when*; it gives no joint angles, sequencing or racket speed. That is the motion model ([TLD-0029](0029-motion-model.md)), which measures physical quantities. The two compose: the network finds the strokes, the motion model measures inside them.

## Scope
**In:**
- the input features;
- the model and its training (`make train-strokes`);
- `LearnedStrokeSpotter` (`learned`) behind `[strokes] spotter`;
- the evaluation against `fusion` on videos it never saw, split by player and by camera view.

**Out:**
- video (pixel) input;
- the racket and ball as inputs in v1 (tested later as additions, see Design);
- 3D lifting, which is its own TLD if the view test below asks for it;
- the far player.

## Design

### The input: the near player's pose only
| Candidate | Size of a 2.5 s window | Verdict |
|---|---|---|
| Video frames | ~10 M numbers (64 × 224 × 224 × 3) | No. Too big for a GTX 1060, and it learns the background, the court colour and the broadcast graphics instead of the stroke. Separating the player is exactly what the pose already does. |
| Pose | ~3 k numbers (64 × 17 × 3) | **Yes.** It's the best signal we have, it's already computed, and it's small enough to train on a CPU. |
| Pose + racket | +64 × 5 × 3 | Not in v1. The racket's detection is still noisy, and a network trained on noisy input learns the noise. Once the racket tracking ([TLD-0028](0028-racket-tracking.md)) is measured as good, it's tried as an extra channel and kept only if it improves held-out results. |
| Pose + ball | +64 × 3 | The same rule as the racket. The ball's job stays the contact time. |

Per frame, from the pose file's smooth track:
- **Keypoints:** the 17 keypoints (x, y, confidence).
- **Normalised:** centred on the middle of the hips and scaled by torso length, so zoom and the player's place on the screen don't matter.
- **Mirrored:** left-handers are mirrored so the racket hand is always on the same side, and forehand means the same thing for everyone. Mirroring every right-hander once also gives a left-handed copy, which doubles the data.
- **Speeds:** frame-to-frame differences, appended.
- **Missing joints:** confidence 0, so the network knows a point is missing instead of reading it as a position.
- **Frame rate:** everything resampled to 25 fps, so 50 and 60 fps videos look the same.

### What it predicts: a label per frame, not a class per clip
A video has many strokes, and nobody cuts them into clips for us, because finding them is half the job. So the model slides a window of about 2.5 s along the video and labels every frame: `none`, `serve`, `forehand`, `backhand`, `forehand_slice`, `backhand_slice` or `unknown`. Overlapping windows are averaged, and each run of frames with the same label becomes a stroke. A 2-hour match is just more windows.

Contact is the ball's turn inside the run (TLD-0016), falling back to the wrist-speed peak. Live labels give a start and an end but no contact, and they're about 0.1–0.2 s noisy at the edges, so the training loss ignores 3 frames each side of every boundary.

### The model
- **First:** a small 1D temporal convolution net, with the joints as channels and dilated convolutions over time. It has about 100k parameters and trains in minutes on the 1060 or a CPU. It lives in `engines/strokes/learned.py`, with training in `engines/strokes/train.py`.
- **Next, only if the small net plateaus:** a graph convolution over the skeleton (ST-GCN), or a small transformer. Published work on racket sports suggests small models do well here, for example a ~560k-parameter transformer on 30-frame pose sequences for tennis strokes, and BST for badminton.

### Pre-trained models: what exists
| Option | What it is | Fit |
|---|---|---|
| A tennis stroke model with released weights | None found. | We train our own. |
| [MotionBERT](https://huggingface.co/walterzhu/MotionBERT) (162 MB; Lite 61 MB) | A motion encoder pre-trained to recover 3D motion from noisy 2D poses. It is fine-tuned for 3D lifting (37 mm error on Human3.6M) and for action recognition. | **The best fit.** One model gives both the 3D lift the motion model needs and a pre-trained encoder to fine-tune for strokes. It takes 17 2D joints (the Human3.6M layout, mapped from our COCO 17). Licence still to check. |
| [MMAction2](https://mmaction2.readthedocs.io/en/1.x/skeleton_models.html) ST-GCN / [PoseC3D](https://github.com/open-mmlab/mmaction2/blob/master/configs/skeleton/posec3d/README.md) | Skeleton action models pre-trained on NTU RGB+D (everyday actions) and FineGYM. | Possible, but it pulls in the whole OpenMMLab stack (mmcv). The code is Apache 2.0; the checkpoints' and NTU's terms are to check. |
| [E2E-Spot](https://arxiv.org/pdf/2207.10213) and successors (T-DEED) | Video models that spot events to the frame. Their tennis set is broadcast Wimbledon and US Open with frame-accurate swing and bounce events. They score 96 mAP within one frame. | Video input, so not as the spotter. Its tennis labels could be a source of contact times, if the footage can be obtained, to check the ball-turn contact against. |
| THETIS, and [tennis ST-GCN work](https://ceur-ws.org/Vol-4254/paper10.pdf) | Amateur strokes filmed with a depth camera or motion capture; 4–12 stroke classes. | Lab views, unlike ours. At most for pre-training on classes. |
| [Hazarika 2026](https://arxiv.org/html/2606.15992) | A pose-sequence transformer for tennis strokes, trained from scratch. Cross-player accuracy goes 47% → 83% between its two settings. | Evidence that cross-player testing is essential and that a small model trained from scratch is the norm. |

**Plan:** train the small net from scratch first. With about 1,000 of our own strokes that should match a fine-tuned model. Then try fine-tuning MotionBERT-Lite's encoder, since it's the same model the 3D lift would use, and keep whichever wins on held-out videos.

### The camera-angle risk
2D pose changes with the view. A broadcast camera high behind the baseline and a court-level practice camera (Fonseca) give different 2D shapes for the same stroke. Three steps, each only if the one before asks for it:
1. **Measure.** Train on broadcast videos and test on court-level ones, then the other way round. If accuracy barely drops, stop here.
2. **View augmentation.** Lift the training poses to 3D once, turn them to many virtual camera angles, and project them back to 2D as extra training examples. The model and running it stay 2D. Errors in the 3D only add variety; they never reach the model's input at run time.
3. **Lift, and face the court.** At run time, lift the pose to 3D (MotionBERT). Then turn it into the court's frame, using the camera orientation recovered from the court fit we already make per shot (the homography gives the rotation and the focal length), with up as up and the player facing the net. Every pose is then described the same way whatever the view, and the near and far players look alike.
   - **The catch:** lifters are trained on lab footage, mostly front-on and slow. Tennis is their hard case: fast arms, blur at contact, a high camera looking down, a small far player.
   - **No 3D ground truth:** we have none, so the checks are plausibility ones: bone lengths stay constant, reprojection lands on the 2D keypoints, and one stroke seen from two views gives similar 3D.

Step 3 is worth doing for the motion model anyway, where shoulder and hip turn and segment sequencing are only real in 3D. So the lift becomes shared ground (its own TLD), not a side project of this one.

## Alternatives considered
- **More rules:** each new view or player needs retuning, and there's nothing to learn from corrections.
- **A video network (E2E-Spot style):** precise, but it's heavy and overfits to broadcast looks, and its tennis set is all one broadcast style.
- **Classifying cut clips:** needs the strokes found first, which is the hard part.

## Risks and open questions
- **Data:** about 1,000 strokes from at least 6 players and both view types, split by video and by player. Slices are rare, so the classes are unbalanced: weight the loss and report per class.
- **Label noise** at the boundaries (TLD-0030): absorbed by ignoring the edges in the loss.
- **Pose quality caps it:** id switches and the wrist blurring at contact. The window gives temporal context, which tolerates single bad frames.
- **Licences** of MotionBERT and MMAction2 checkpoints, checked before any is used. Weights stay out of git, as for the racket model.

## Changes made while building it
- **Live labels have no contact**, so the evaluation gains a section for them. A prediction counts when its contact falls inside the label's start and end; the class is checked on those pairs. Contact-labelled videos are scored as before.
- **Trained only on the labelled stretch.** Each video is trained from its first label's start to its last label's end, 2 s either side. Outside that stretch a stroke may just not be labelled yet, and teaching it as `none` would teach the net to miss strokes.
- **No mirrored copies.** The features already mirror left-handers onto the right, so a mirrored right-hander gives the same input. There's nothing to double.
- **The weights** go in `data/models/strokes-tcn.pt` with its `.json`: videos per split, steps, commit, and per-frame scores on train and test. `[strokes] weights` names another file.
- **The net:** 85 features per frame, 64 channels, dilations 1–16, a 2.5 s receptive field, about 70k parameters. 3000 steps of 16 crops take about 2 minutes on 4 CPU threads; I made no GPU run.

## Results (2026-12-20, 210 labelled strokes on 3 videos, all broadcast)
Each run holds one video out and trains on the other two (`make train-strokes ARGS="--test VIDEO"`). Fusion fits nothing, so it scores on the same held-out video. Contacts are within ±0.15 s; for live labels, the contact must be inside the label.

| Held out | Trained on | Spotter | Stroke P / R / F1 | Right type (of matched) | Per-frame accuracy |
|---|---|---|---|---|---|
| Ferrer US Open (176 live labels) | IW + Serve 2022, 34 strokes | **learned** | 0.69 / 0.76 / 0.72 | **128/133 (96%)** | 0.71 |
| | | fusion | **0.90 / 0.86 / 0.88** | 89/151 (59%) | — |
| Djokovic IW (16 contacts) | Ferrer + Serve 2022, 193 strokes | **learned** | 0.63 / 0.75 / 0.69 | 12/12 | 0.78 |
| | | fusion | **0.88 / 0.94 / 0.91** | 14/15 | — |

- **Default:** `learned` stays off. It loses on finding strokes on both held-out videos, so the first acceptance criterion is unmet and `fusion` stays the default.
- **Overfitting:** train accuracy is 1.00 in both runs. Three videos is too few. The roadmap's ~1,000 strokes from at least 6 players is still the bar, and this run is 210 strokes from 2 players.
- **Type is the net's strength:** on Ferrer it names the type right 96% of the time, against fusion's 59%, after training on only 34 strokes from another player. A hybrid is the obvious next step and is not built: fusion's contacts, the net's class at each contact.
- **The cross-view test can't run yet:** every labelled video is broadcast from behind. It needs a court-level video (Fonseca) labelled.

## Acceptance criteria
- [ ] (unmet: loses, Results) `make eval-strokes ARGS="--spotter learned"` on held-out videos (other players, both views), next to `fusion`. Learned becomes the default only if its stroke F1 (±0.15 s on contact) and macro-F1 are ≥ fusion's on the held-out set.
- [ ] (waits for a labelled court-level video) The cross-view test (step 1 above), written here with numbers.
- [x] A unit test on synthetic poses: two different synthetic swings in one sequence give two runs with the right labels.
- [x] The model's `.json` records its data, split, metrics and commit, as [docs/mlops.md](../mlops.md) describes.

## Rollout and rollback
`[strokes] spotter = "learned"` once it wins; `"fusion"` brings back the current spotter. The model file lives in `data/models/`.

## Tasks
- [x] Live labelling (TLD-0030); labels on ~10 videos still to do (3 so far).
- [x] Score `fusion` on them; the honest baseline (Results).
- [x] Features, the small TCN, `make train-strokes`, `LearnedStrokeSpotter`, with the unit test.
- [ ] The cross-view test; then a 3D lift TLD if it asks for one.
- [ ] Optional channels: racket, ball. Fine-tune MotionBERT-Lite.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Features, model, training, evaluation | `mlops`, `cv-engineer` | inline |
| 3D lift and the court frame | `cv-engineer` | later TLD |
