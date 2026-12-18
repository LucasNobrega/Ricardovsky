# TLD-0010: Automatic stroke detection and classification (evaluation)

**Status:** Draft · **Date:** 2026-12-18 · **PR:** —

## Goal

Find each stroke in a video automatically: **when** the contact happens and **which** stroke it is. The labels are the ones we already use (serve, forehand, backhand, forehand volley, backhand volley, overhead, other).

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
- spin (slice vs topspin), shot direction and outcome;
- the far player;
- ball tracking (TrackNet);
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
- **Volley:** the ankles are high in the image (near the net) and the backswing is short. This is a pixel proxy until phase 6.
- **Other:** a low peak or low keypoint confidence.
- **Knobs:** every threshold is a named parameter and is recorded in the report. They will move to TLD-0008 config.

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
  - THETIS skeletons, re-extracted with our YOLO-pose, which has the closest class set;
  - our own YOLO-pose run over F3Set broadcast clips (FH/BH/volley/serve per shot; research use only, kept local).
- **Kept only** if it beats stage 1 on held-out players. The stage 1 contact detector stays as its trigger.

**Where the code lives:** `engines/strokes/` if TLD-0009 has landed. Otherwise one file next to `track.py`, moved with the rest by 0009. It reads pose files and labels and writes nothing into the DB.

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

- **Too few labels.** Today there are 34 labels, all one player: 17 serves, 9 backhands, 8 forehands, and no volleys, overheads or others. Stage 1 needs no training labels, but **trusting** its numbers needs about 30–50 labels per class across at least 3 videos. Stage 2 needs about 100+ per class across several players. **Question:** how many more videos and labels can the owner produce? This is the real bottleneck.
- **Class set.** **Question:** start with serve / forehand / backhand (+ volley), and keep overhead and other for later? (Proposal: yes. Report all 7, gate on 3–4.)
- **Viewpoint.** From behind the baseline the far arm is hidden on backhands and depth is ambiguous. Broadcast cuts break windows, which the cut-aware speed handles.
- **Dataset licences.** THETIS has no stated licence, and F3Set is research-only with YouTube links. These are local pretraining only: never committed or redistributed, and named in the report.
- **Citations.** Two 2026 preprints quoted here (arXiv 2606.15992, 2610.38042) need to be checked before they are cited in the PR or the README.

## Acceptance criteria

- [ ] `make eval-strokes` prints a leave-one-video-out report over every labelled video:
  - detection P, R, F1 and timing error at ±0.15 s, ±0.10 s and ±2 frames;
  - per-class F1, macro-F1 and the confusion matrix;
  - the class counts.
- [ ] Unit tests on synthetic keypoint tracks (no GPU, run in CI):
  - a speed peak is found at the right frame;
  - no peak is found across a cut;
  - mirroring flips forehand and backhand;
  - a wrist above the head is classified as a serve.
- [ ] A **decision**, recorded in this TLD with the numbers: stage 1 is enough, or which class needs stage 2. The provisional bar is contact F1 ≥ 0.8 at ±0.15 s, and per-class F1 ≥ 0.8 on serve, forehand and backhand. The owner can change it.
- [ ] If stage 2 is built, it is compared with stage 1 on the same folds and kept only if it is better.
- [ ] Docs: `docs/architecture.md` (the strokes engine and its report) and theory notes on action spotting vs classification and on evaluation with few labels. CI is green.

## Rollout and rollback

This adds one new module and a make target. It changes no existing behaviour, schema or UI. Rollback: revert the PR.

## Tasks

- [ ] **Owner:** label more strokes. Aim for at least 30 per class for serve, forehand and backhand, across at least 3 videos, plus some volleys.
- [ ] **A: stage 1:** contacts, rules and tests.
- [ ] **B: evaluation harness:** matching, metrics, folds, report and `make eval-strokes`.
- A and B run **in parallel**: B tests against hand-made predictions. Ideally they run after TLD-0009, so the code lands in `engines/strokes/`.
- [ ] **C (gated by the decision): stage 2.** The GRU or 1D-CNN, optional pretraining, and comparison.
- [ ] Senior-engineer gate, then the PR.

## Skills

| Task | Skill(s) |
|---|---|
| Contact detection, rules, mirroring, cut handling | `cv-engineer` |
| Evaluation design, splits, metrics, report, stage 2 training and weights | `mlops` |
| Reading labels from the DB (read-only) | `db-manager` |
| `make eval-strokes`, CI test job | `devops` |
| Theory notes (spotting vs classification, few-label evaluation) | `mentor` |
| Review before the PR | `senior-engineer` |
