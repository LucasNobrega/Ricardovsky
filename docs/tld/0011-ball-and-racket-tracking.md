# TLD-0011: Ball and racket tracking

**Status:** Draft · **Date:** 2026-12-18 · **PR:** —

## Goal

Find the ball and the near player's racket in every frame, keep them as tracks, and draw them over the video on the Labelling page, next to the skeleton.

Roadmap: **phase 3** (racket: detection first; fine-tuned keypoints and point tracking stay later steps). Proposal: phase 3 also takes the ball. Stroke classification ([TLD-0010](0010-automatic-stroke-classification.md)) does not depend on this; later, the racket's path can sharpen slice vs topspin and the ball can sharpen contact timing.

## Scope

**In:**
- ball detection and a cleaned-up ball track (outliers dropped, short gaps filled);
- racket boxes, and the near player's racket chosen per frame;
- an objects file per video, next to the pose file;
- a pipeline step that writes it, run from the Pipeline panel;
- "Ball" and "Racket" overlay layers on the Labelling page;
- an evaluation of ball detection on public labelled frames, and coverage numbers on our clips.

**Out:**
- racket keypoints (head, throat, butt), which need a fine-tuned model and labelled data: a later phase 3 step;
- 3D ball position, bounces, speed in km/h (they need the court: phase 6);
- the far player's racket;
- feeding ball or racket into the stroke classifier (a follow-up to TLD-0010);
- a labelling tool for ball or racket positions.

## Design

```mermaid
flowchart LR
  V[video] --> B["ball: heatmap model on 3 frames<br/>(TrackNet / WASB)"] --> BT[ball track<br/>outliers, gaps]
  V --> R["racket: YOLO26 COCO detect<br/>class 'tennis racket'"] --> RA[near player's racket<br/>nearest box to racket-hand wrist]
  P[data/poses/clip.json] --> RA
  BT & RA --> O["data/objects/clip.json"] --> UI[Labelling page:<br/>Ball and Racket layers]
```

**Ball.** A broadcast tennis ball is a few pixels wide and blurred, so a general detector misses it.
- **Model:** TrackNet (Huang et al., 2019): an encoder-decoder that takes 3 consecutive frames and outputs a heatmap of the ball, trained on broadcast tennis. WASB (Tarashima et al., BMVC 2023) is a stronger baseline from the same family, with tennis weights. Both have public PyTorch code and weights. **To verify** before choosing: weights, licence, and torch 2.14 compatibility.
- **Track:** the heatmap peak per frame, if above a threshold. Then a small pass drops jumps that no ball can make between two frames, and fills gaps up to ~0.1 s linearly. Gaps are never filled across a camera cut (the pose file's `id_switches`).
- **Fallback:** YOLO26's COCO class `sports ball` needs no new model but is expected to miss most broadcast frames. It is the baseline the chosen model must beat.

**Racket.**
- **Detection:** YOLO26 detect, COCO class `tennis racket`. It is the same ultralytics package we already pin, plus one more weights file (`yolo26m.pt`).
- **Near player's racket:** per frame, the racket box nearest the near player's racket-hand wrist (from the pose file and `players.hand`), within one forearm length. No box near the wrist means no racket in that frame. This step needs the pose file, so the objects step runs after Track.

**Objects file, contract v1** (`data/objects/<filename>.json`, written atomically like pose files):

```json
{"version": 1, "video": "clip.mp4", "fps": 25.0, "frames": 4280,
 "ball":   [[x, y, conf] | null, ...],
 "racket": [[cx, cy, w, h, conf] | null, ...],
 "params": {"ball_model": "...", "racket_model": "yolo26m.pt", "ultralytics": "8.4.244", "...": "...", "commit": "..."}}
```

One entry per decoded frame, in source pixels, as in the pose file. Its settings go in a `[objects]` section of `ricardovsky.toml` ([TLD-0008](0008-application-configuration.md)) and are recorded in `params`.

**Code.**
- `engines/objects/`: `ball.py`, `racket.py`, `pipeline.py` (pure: video and keypoints in, contract dict out), plus a small `params.py` like the pose engine's.
- The worker gains the `objects` step. The `jobs.step` `CHECK` allows only `pose` today, so this needs a DB migration (a table rebuild, like TLD-0010's migration 3; whichever lands second takes the next number).
- API: `GET /api/videos/{id}/objects` serves the file, like `/pose`. `POST /api/videos/{id}/jobs` accepts `{step: "objects"}`, with `409` when there is no pose file yet.
- UI: the Pipeline panel gets a second row, "Track ball and racket". The overlay gets a Ball layer (a dot plus a fading trail of ~0.3 s) and a Racket layer (its box). Both are toggles, kept across reloads like the others.

**Evaluation.**
- **Ball:** on the TrackNet tennis dataset (public labelled broadcast frames, used locally only): precision, recall and F1 with a hit inside 4 px, against the `sports ball` fallback.
- **Ball and racket on our clips:** coverage (share of frames with a detection) and the number of rejected jumps. These are numbers only in the PR, never frames of the footage.
- **Racket:** the owner frame-steps through a few strokes and checks the box is on the racket near contact. There are no racket labels to score against.

**Speed.** Both models run on the GTX 1060 in FP32, offline, one job at a time. The worker already serialises jobs, so the GPU is never shared between steps.

## Alternatives considered

| Option | Verdict | Why |
|---|---|---|
| YOLO `sports ball` only | baseline | no new model, but small blurred balls are mostly missed |
| TrackNet / WASB heatmap | proposed | built for this: tiny fast balls, uses motion across 3 frames, tennis weights |
| Fine-tune YOLO on tennis-ball frames | later | needs labelled frames we don't have |
| Racket keypoints now (fine-tuned pose model) | later | needs a labelled racket dataset; boxes come first |
| Put ball and racket into the pose file | no | keeps contract v1 stable and lets each step re-run alone |
| Run both models inside the Track step | no | one step per model keeps progress, cancel and re-runs simple |

## Risks and open questions

- **Licences and weights:** TrackNet and WASB code and weights, and the TrackNet dataset: check licences before adding any. Weights stay out of git, like `*.pt` today.
- **Broadcast motion blur and occlusion** near contact: the ball is often hidden by the player or the racket there. Expect gaps exactly where TLD-0010 would want the ball most.
- **Racket from behind the baseline:** the near player's racket is often edge-on or hidden by the body, so the box may be missing on backhands.
- **Disk:** an objects file is small (tens of KB per minute of video), but the disk is 90 % full; nothing else is stored.
- **Question:** is a box enough for the racket for now, with keypoints as the next phase 3 ticket? (Proposal: yes.)
- **Question:** ball first, racket second, as two PRs? (Proposal: one PR. The racket part is small, and both share the file, the step and the UI.)

## Acceptance criteria

- [ ] `make objects VIDEO=data/<clip>` writes `data/objects/<clip>.json` matching contract v1, with `frames` equal to the pose file's.
- [ ] The Pipeline panel runs, shows progress for, and cancels the objects step; `409` before a pose file exists.
- [ ] Ball and Racket layers draw on the Labelling page and survive reload; a missing objects file shows a hint, no console errors.
- [ ] The ball model beats the `sports ball` baseline on F1 on the public tennis frames; both numbers are in the PR.
- [ ] Coverage of ball and racket on the Djokovic clips is in the PR (numbers only).
- [ ] Tests (no GPU, in CI): the ball track drops an impossible jump and fills a short gap but not across a cut; the near racket is the box nearest the wrist and none beyond the forearm limit; the migration keeps every job; the API serves the file and refuses the step without a pose file.
- [ ] `docs/architecture.md` (objects engine, file, step, API, layers) and the README are updated. CI is green.

## Rollout and rollback

Additive: a new engine, file, step and two layers. The DB migration changes `jobs` only; back up `data/ricardovsky.db` before deploying. Rollback: revert the PR, restore the backup, delete `data/objects/`.

## Tasks

- [ ] **Spike:** choose the ball model (TrackNet vs WASB): weights, licence, torch 2.14, F1 on the public frames.
- [ ] **A:** `engines/objects/` (ball, track clean-up, racket, near-racket choice), `make objects`, tests.
- [ ] **B:** migration (`objects` step), worker step, `/objects` route, job `409`.
- [ ] **C:** Pipeline row, Ball and Racket layers.
- One branch and one PR; A, B and C are commits on it.

## Skills

| Task | Skill(s) |
|---|---|
| Ball model choice, weights, licence, evaluation, GPU speed | `mlops` |
| Heatmap peaks, track clean-up, near-racket choice, frame sync | `cv-engineer` |
| `jobs.step` migration | `db-designer` + `db-manager` |
| Pipeline row, layers | `ui-ux-designer` |
| `make objects`, weights download, pins | `devops` |
| Review before the PR | `senior-engineer` |
