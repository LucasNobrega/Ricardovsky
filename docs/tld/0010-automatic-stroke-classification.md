# TLD-0010: Automatic stroke detection and classification (evaluation)

**Status:** Implemented · **Date:** 2026-12-18 · **PR:** #13

## Goal

Find each stroke in a video automatically: **when** the contact happens and **which** stroke it is. The owner's class set (2026-12-18):

| Class | DB value | Meaning |
|---|---|---|
| Serve | `serve` | |
| Forehand | `forehand` | topspin or flat forehand groundstroke |
| Backhand | `backhand` | topspin or flat backhand, one- or two-handed |
| Forehand slice | `forehand_slice` | new |
| Backhand slice | `backhand_slice` | new |
| Unknown | `unknown` | anything else, or not sure: volleys, overheads, low confidence |

The labelling types `forehand_volley`, `backhand_volley` and `overhead` stay for labelling, and count as Unknown in the evaluation.

This ticket is an **evaluation**:
- build the cheapest method that could work;
- measure it honestly against the hand labels;
- decide from the numbers whether a neural network is worth adding.

**Roadmap:** this is outside the phase table. It builds on phase 1 (keypoints), phase 4 (labels from the Labelling page) and phase 5 (evaluation discipline). Proposal: add it as **phase 7, stroke recognition**.

The owner asked to evaluate the network in [Ganser et al., "Classification of Tennis Shots with a Neural Network Approach", Sensors 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8433919/).
- **What it is:** a **wrist-sensor** study. Its inputs are accelerometer, gyroscope, magnetometer and audio, from 5,682 shots by 16 mostly amateur players.
- **What it reports:** F1 96 % on forehand, backhand and serve, and 94 % on 5 classes with slice and topspin.
- **Why we can't use it:** it uses no video, so its model cannot take our keypoints. No code, data or weights are public. Its folds are stratified over pooled shots, not split by player, so the score is likely optimistic for unseen players.
- **What we keep is its recipe:**
  - a cheap trigger to find candidate shots, then a small classifier on about 1 s around the trigger;
  - a small 1D FCN/ResNet as that classifier;
  - mirroring for left-handers.

## Scope

**In:**
- contact detection from the keypoints;
- a rule-based stroke classifier;
- an evaluation harness against the `strokes` table, with a report.
- A **gated** second stage: a small learned model on keypoint windows. It is built only if stage 1 misses its bar on a class, and kept only if it beats stage 1.

**Out:**
- showing predictions in the UI (ghost strokes to accept or reject), which is its own TLD once the numbers are known;
- topspin vs flat, shot direction and outcome;
- the far player;
- ball and racket tracking: [TLD-0011](0011-ball-and-racket-tracking.md). This ticket uses pose only; 0011's racket path can sharpen slice detection later;
- court geometry (phase 6), so "near the net" is a pixel proxy for now.

## Design

```mermaid
flowchart LR
  P[data/poses/clip.json<br/>raw + smooth keypoints] --> C[contacts<br/>racket-wrist speed peaks]
  C --> K[classify<br/>rules on a ~1 s window]
  K --> O[predicted strokes<br/>type, contact_s, score]
  L[(strokes table<br/>hand labels)] --> E[evaluate<br/>leave-one-video-out]
  O --> E --> R[report: detection F1, timing error,<br/>per-class F1, confusion matrix]
```

**Stage 1: rules, no training.** This is pure numpy over the pose file, with no new dependency.

- **Contact:** a peak in the racket-hand wrist speed, from the smoothed keypoints, normalised by torso length so zoom drops out. Non-max suppression keeps peaks at least about 0.5 s apart, above a minimum height. Speeds are never taken across an `id_switches` frame (a camera cut) or a gap.
- **Handedness:** taken from `players.hand`. Left-handers are mirrored in x.
- **Serve / overhead:** the racket wrist is above the head in the ~0.5 s before contact. It is a serve when it is the first contact after a cut, or the other wrist is raised (the toss). Otherwise it is an overhead.
- **Forehand / backhand:** the racket wrist's side of the shoulder midline at contact. Two-handed backhands put both wrists on the same side, which still reads as a backhand.
- **Slice vs topspin:** the swing path through contact, in torso lengths. Topspin swings low to high and finishes with the wrist above the shoulder. Slice swings high to low and finishes around the waist, out in front. The cue is the racket wrist's height change over ~0.2 s before and after contact. Without the racket this is the weakest rule, so slices are the likeliest class to need stage 2.
- **Unknown:** a low peak, low keypoint confidence, the ankles high in the image (near the net: volleys; a pixel proxy until phase 6), or a slice/topspin score too close to call.
- **Knobs:** every threshold is a named parameter, recorded in the report, and goes in a `[strokes]` section of `ricardovsky.toml` ([TLD-0008](0008-application-configuration.md)).

**Stroke phases.** Contact is the anchor; the classifier reads a fixed window around it (0.6 s before to 0.4 s after) and never the start or end, so a fuzzy boundary can't change the class. Start and end are boundaries for the label (timeline bar, clip cuts), scored by mean absolute error only, with no bar. The same definitions are the labelling guide, so labels and predictions measure the same thing:

| Mark | Groundstroke | Serve | Detected as | Fallback |
|---|---|---|---|---|
| Start | split-step landing: the last hop before contact | the toss starts: arms leave the ready position | the last hip dip-and-rebound in 1.5–0.3 s before contact | contact − 1.0 s |
| Contact | racket meets ball | same | racket-wrist speed peak | — |
| End | follow-through done: the wrist stops | landing after the serve | wrist speed falls below a threshold after contact | contact + 0.6 s |

The split step is the shakiest mark: the feet are often hidden or blurred, and a rushed ball may have no clean hop, hence the fallback. The owner may need to move some existing labels' start or end to match.

**Label set: DB migration 3** (`shared/schema-3-stroke-types.sql`).
- SQLite can't alter a `CHECK`, so the step rebuilds `strokes`: create the new table, copy the rows, drop the old one, rename, in one transaction. `PRAGMA foreign_keys` is off during the rebuild, and `foreign_key_check` runs before the commit.
- The new `CHECK` adds `forehand_slice`, `backhand_slice` and `unknown`. Existing `other` rows become `unknown` (there are none today), so `other` leaves the list.
- `frontend/common.js` `TYPES` gains the two slices and renames Other to Unknown. The number keys follow the list: `1`–`9`.
- Existing forehands and backhands are topspin by default. The owner re-checks them on the Labelling page and changes any slice.

**Evaluation harness.**
- **Matching:** predicted contacts are matched one to one with labelled `contact_s`, nearest first. Tolerances are ±0.15 s (main), ±0.10 s and ±2 frames.
- **Detection:** precision, recall, F1 and mean absolute timing error.
- **Classification:** on matched contacts, per-class precision, recall and F1, macro-F1, balanced accuracy and a confusion matrix. Also end-to-end F1, which needs the right time and the right class.
- **Splits are always by video,** leave-one-video-out, and by player once there is more than one. They are never by frame or window, because adjacent frames leak. Thresholds are tuned only on the training folds.
- **Report:** the class counts, and each number with its sample size. With 30 labels a class at 80 %, the 95 % interval is about ±14 points.
- **Output:** a markdown report, made with `make eval-strokes`. It goes in the PR as numbers only, with no frames from broadcast footage.

**Stage 2 (gated): a small learned model.**
- **Model:** a GRU or 1D-CNN in plain torch (the paper's FCN shape) on about 1 s windows around contact. Input: normalised COCO-17 points plus velocities.
- **Training:** a few minutes on the GTX 1060 in FP32. Pascal gains nothing from FP16.
- **Pretraining options:**
  - THETIS skeletons, re-extracted with our YOLO-pose. Its 12 classes include forehand slice, backhand slice and three serve types, so it is the closest class set;
  - our own YOLO-pose run over F3Set broadcast clips (FH/BH/volley/serve per shot; research use only, kept local).
- **Kept only** if it beats stage 1 on held-out players. The stage 1 contact detector stays as its trigger.

**Where the code lives:** `engines/strokes/` (pure: keypoints in, predictions out), with a CLI in the worker for `make eval-strokes`, which reads the labels read-only. Nothing is written to the DB.

## Alternatives considered

The survey covers sources as of Dec 2026; links are in the PR. Recent arXiv preprints are marked and need checking before anyone cites them.

| Option | Verdict | Why |
|---|---|---|
| Ganser et al. 2021 (wrist IMU) | design reference only | wrong input; no code, data or weights; probable player leakage |
| Small GRU or 1D-CNN on keypoints | stage 2 | plain torch, tiny. A 2026 preprint with player-disjoint tests (Hazarika et al., arXiv 2606.15992, *to verify*) got only 74 % FH/BH from 1,281 strokes and 7 players, so a model is not automatically better than rules |
| ST-GCN / CTR-GCN / PoseC3D (pyskl, MMAction2) | avoid for now | strong on NTU, but pyskl is unmaintained and MMAction2's mmcv stack needs source builds on torch 2.14, for a small gain at our label count |
| MotionBERT | avoid for now | H36M joint layout and heavier setup than our data justifies |
| VideoMAE / SlowFast / X3D (RGB) | avoid | 35–86 M parameters overfit tens of labels, FP32 on 6 GB is tight, and the VideoMAE checkpoint is CC BY-NC. We already have pose |
| E2E-Spot (RGB, pretrained tennis weights) | optional spike, contact timing only | about 96 mAP at ±1 frame on Wimbledon/US Open broadcast. Reported to collapse off the broadcast view without fine-tuning. No FH/BH labels |
| ActionFormer and segment-localisation models | avoid | strokes are point events (spotting); it also needs an I3D feature pipeline and more than 10 GB for inference |
| TrackNet ball reversal | avoid for now | a project in itself |
| Audio onsets (racket–ball sound) | later refinement | could snap a pose contact to the nearest onset within ±150 ms; broadcast audio may be missing, offset or noisy |
| Zero-shot video-language models | avoid | reported about 0.1 s off on contact timing |

## Risks and open questions

- **Too few labels.** Today there are 34 labels, all one player: 17 serves, 9 backhands, 8 forehands, and no slices. Stage 1 needs no training labels, but **trusting** its numbers needs about 30–50 labels per class across at least 3 videos. Stage 2 needs about 100+ per class across several players. **Question:** how many more videos and labels can the owner produce? This is the real bottleneck.
- **Class set.** Settled by the owner: serve, forehand, backhand, forehand slice, backhand slice, Unknown. **Question:** keep `forehand_volley`, `backhand_volley` and `overhead` as labelling types counted as Unknown, or drop them in migration 3? (Proposal: keep them. They cost nothing, and a later ticket may classify volleys.)
- **Slices are rare** in modern men's broadcast tennis, mostly backhand slices, and forehand slices are rarer still. 30 of each may take many videos. **Question:** gate on serve, forehand, backhand and backhand slice, and report forehand slice without a bar? (Proposal: yes.)
- **Viewpoint.** From behind the baseline the far arm is hidden on backhands and depth is ambiguous. Broadcast cuts break windows, which the cut-aware speed handles.
- **Dataset licences.** THETIS has no stated licence, and F3Set is research-only with YouTube links. These are local pretraining only: never committed or redistributed, and named in the report.
- **Citations.** Two 2026 preprints quoted here (arXiv 2606.15992, 2610.38042) need to be checked before they are cited in the PR or the README.

## Acceptance criteria

- [x] `make eval-strokes` prints a leave-one-video-out report over every labelled video:
  - detection P, R, F1 and timing error at ±0.15 s, ±0.10 s and ±2 frames;
  - per-class F1, macro-F1 and the confusion matrix;
  - the class counts.
- [x] Unit tests on synthetic keypoint tracks (no GPU, run in CI):
  - a speed peak is found at the right frame;
  - no peak is found across a cut;
  - mirroring flips forehand and backhand;
  - a wrist above the head is classified as a serve;
  - a high-to-low swing is a slice, a low-to-high one is not.
- [x] Migration 3: a v2 DB gains the new types and keeps every row (`other` → `unknown`); `foreign_key_check` and `integrity_check` pass. The Labelling page offers the two slices and Unknown.
- [x] A **decision**, recorded in this TLD with the numbers: stage 1 is enough, or which class needs stage 2. The provisional bar is contact F1 ≥ 0.8 at ±0.15 s, and per-class F1 ≥ 0.8 on serve, forehand and backhand, ≥ 0.7 on backhand slice. Forehand slice and Unknown are reported without a bar. The owner can change it.
- [ ] If stage 2 is built, it is compared with stage 1 on the same folds and kept only if it is better.
- [x] Docs: `docs/architecture.md` (the strokes engine, its report, the new types). CI is green.

## Decision (2026-12-18)

`make eval-strokes` on the labels so far: 2 videos, 1 player, 33 contacts.

| Measure | Result | Bar |
|---|---|---|
| Contact F1, ±0.15 s, all | 0.83 (mean timing error 62 ms) | ≥ 0.8 |
| — Indian Wells (rallies) | 0.91 | |
| — US Open (serves) | 0.76: P 0.64, R 0.94 | |
| Serve F1 | 0.97 (16 matched) | ≥ 0.8 |
| Forehand F1 | 0.91 (6) | ≥ 0.8 |
| Backhand F1 | 1.00 (9) | ≥ 0.8 |
| Slices, Unknown | not measured: no labels | |
| Start error | serve 0.49 s, other 0.24 s | no bar |
| End error | serve 0.12 s, other 0.48 s | no bar |

- **Stage 1 meets the bar** on what can be measured, so stage 2 is **not built** yet.
- **The numbers are optimistic.** The thresholds were set while looking at these two videos, and there is one player. The US Open precision is probably low because rally strokes after the serves were never labelled.
- **Next:** re-run after the owner labels at least 3 new videos, including backhand slices. Stage 2 is built for slices if their F1 stays below 0.7.

**As built:**
- Contact: the peak speed of the **faster** wrist, since the other wrist leads on two-handed backhands.
- Serve: the racket wrist ≥ 0.5 torso above the shoulders at contact and the toss arm that high earlier. The nose is never seen from behind, so the head can't be the reference.
- Forehand vs backhand: the gap between the wrists at contact (forehand > 0.7 torso, on the racket side). The wrist's side of the shoulder midline barely separated them on real strokes, while the gap is over 1.0 on forehands and under 0.45 on two-handed backhands.
- End: the wrist-speed rule for serves too, not the landing.
- The knobs are `StrokeParams` fields, printed in the report. The `[strokes]` section of `ricardovsky.toml` waits until predictions ship into the UI.
- The code lives in `engines/strokes/` (`detect.py`, `evaluate.py`); the CLI that reads the labels is `python -m worker eval-strokes`.

## Rollout and rollback

This adds one engine, a make target, and migration 3 (new stroke types). Back up `data/ricardovsky.db` before deploying. Rollback: revert the PR and restore the backup; migrations are forward-only.

## Tasks

- [x] **A: migration 3 + types** in the Labelling page. First, so the owner can label slices.
- [ ] **Owner:** re-check existing forehands and backhands for slices, then label more. Aim for at least 30 per class for serve, forehand, backhand and backhand slice, across at least 3 videos.
- [x] **B: stage 1:** contacts, rules and tests.
- [x] **C: evaluation harness:** matching, metrics, folds, report and `make eval-strokes`.
- One branch and one PR; A, B and C are commits on it. A can ship first as its own small PR, so labelling starts while B and C are built.
- [ ] **D (gated by the decision): stage 2.** The GRU or 1D-CNN, optional pretraining, and comparison.
- [ ] Senior-engineer gate, then the PR.

## Skills

| Task | Skill(s) |
|---|---|
| Contact detection, rules, mirroring, cut handling | `cv-engineer` |
| Evaluation design, splits, metrics, report, stage 2 training and weights | `mlops` |
| Migration 3 (table rebuild), reading labels read-only | `db-designer` + `db-manager` |
| New types in the type picker and keys | `ui-ux-designer` |
| `make eval-strokes`, CI test job | `devops` |
| Review before the PR | `senior-engineer` |
