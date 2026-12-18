# TLD-0011: Ball and racket tracking

**Status:** Approved · **Date:** 2026-12-19 · **PR:** —

## Goal

Find the ball and the near player's racket in every frame, clean them into tracks, and draw them over the video on the Labelling page. This is [roadmap](../roadmap.md) **phase 5**, and it feeds phase 6:
- the ball and racket side of the body give forehand vs backhand;
- the racket path gives slice vs topspin;
- ball, racket and wrist tracks together give the exact contact moment.

(The first draft, from before the roadmap rewrite, had racket boxes only and keypoints "later, for lack of labelled data". A public racket-pose dataset now exists, so this draft goes straight to keypoints.)

## Scope

**In:**
- **Ball:** a multi-frame heatmap detector, then a physics clean-up into a track: outliers dropped, gaps filled along the fitted flight, nothing across a cut.
- **Ball bounces:** where the ball meets the ground, in court metres through the TLD-0014 court of that frame.
- **Racket:** a box and 5 keypoints (top, bottom, handle, left, right) from a YOLO pose model fine-tuned on RacketVision tennis; the near player's racket chosen per frame by the racket-hand wrist.
- **Output:** an objects file per video, written by an `objects` pipeline step (after Body pose).
- **Page:** Ball and Racket overlay layers.
- **Evaluation:** on public labelled frames, and coverage on our clips.

**Out:**
- the ball in 3D, speed in km/h, spin: phase 7;
- using ball and racket in the stroke classifier: phase 6;
- correcting ball or racket by hand: a later ticket, with #19 (learning from corrections);
- the far player's racket.

## Design

```mermaid
flowchart LR
  V[video] --> B["ball heatmap model<br/>3+ frames in"] --> PH["physics clean-up:<br/>parabola per flight,<br/>split at hits and bounces"]
  V --> R["racket: YOLO26-pose<br/>fine-tuned on RacketVision tennis"] --> NR["near player's racket:<br/>nearest to the racket-hand wrist"]
  P[pose file] --> NR
  C[(court_shots)] --> BO[bounces in metres]
  PH --> BO
  PH & NR & BO --> O["data/objects/clip.json"] --> UI[Ball and Racket layers]
```

**Ball: which model.** A broadcast ball is a few pixels wide and often a blurred streak.
- **Per-frame detectors** (YOLO `sports ball`) mostly miss it. They are the baseline to beat.
- **General video trackers** (SAM 2, CoTracker) are built for objects with shape and texture, need a prompt each time the ball reappears, and are too heavy for a GTX 1060 over full videos. No published result shows them working on tiny fast balls.
- **The family built for this** takes several consecutive frames and outputs a heatmap of the ball. A **spike** compares three candidates on the same data and picks one:

| Candidate | What it adds | Notes |
|---|---|---|
| TrackNetV3 | background estimation; trajectory repair that fills missing points | a multi-scale V3 topped precision and recall in the RacketVision benchmark, ahead of WASB, across 3 racket sports ([arXiv 2511.17045](https://arxiv.org/abs/2511.17045)) |
| TrackNetV4 | motion-attention maps on top of V2/V3 (ICASSP 2025) | better than V2/V3 on tennis in its own paper ([arXiv 2409.14543](https://arxiv.org/abs/2409.14543)) |
| WASB | HRNet heatmap baseline across ball sports (BMVC 2023) | tennis weights published |

(TrackNetV5, a Dec 2025 preprint, claims more; it joins the spike only if its code and weights are out.)

**Ball: track (`engines/objects/ball.py`, numpy).** Between two events (a hit or a bounce) a ball's image path is close to a parabola.
- Split the detections into flights where the velocity turns sharply, then fit each flight with RANSAC.
- Points far from their flight's fit are dropped. Gaps up to `max_gap_s` (0.2 s) inside a flight are filled from the fit.
- Never across a cut (the court shots' boundaries) or across an event.
- A bounce is an event where the vertical image velocity flips from down to up. Its image point goes through that frame's court homography into metres; a frame with no court has no bounce position.

**Racket (`engines/objects/racket.py`).**
- **Model:** YOLO26-pose (the ultralytics package we already pin), fine-tuned on the RacketVision tennis split (box + 5 keypoints).
- **Training:** one-off, on the GTX 1060, via `make train-racket`: script and settings in the repo, weights and dataset in `data/` (local, never in git). The run is recorded (dataset version, epochs, metrics) in `params`.
- **Near racket:** per frame, the racket whose handle is nearest the near player's racket-hand wrist (pose file, `players.hand`), within one forearm length; else none.

**Objects file, contract v1** (`data/objects/<filename>.json`, written atomically like the pose file):
```json
{"version": 1, "video": "clip.mp4", "fps": 25.0, "frames": 4280,
 "ball": [[x, y, conf] | null, ...],
 "ball_fill": [frame, ...],
 "events": [{"frame": 812, "kind": "bounce" | "hit", "court": [x_m, y_m] | null}, ...],
 "racket": [{"box": [cx, cy, w, h], "kp": [[x, y, conf] x 5]} | null, ...],
 "params": {"ball_model": "...", "racket_model": "...", "...": "...", "commit": "..."}}
```
One entry per decoded frame, in source pixels, like the pose file. `ball_fill` lists the frames filled from a fit rather than seen. Settings go in `[objects]` of `ricardovsky.toml`.

**Pipeline and API.**
- Worker step `objects`. It needs the pose file and uses the court when there is one.
- Migration 6 adds `objects` to the `jobs.step` `CHECK`.
- `GET /api/videos/{id}/objects` serves the file, like `/pose`. A job before a pose file exists → `409`.

**Labelling page.**
- Pipeline step "Ball and racket".
- **Ball layer:** a dot with a fading ~0.3 s trail; filled points hollow (not colour alone); bounce marks.
- **Racket layer:** the 5 keypoints and the head outline, dark-outlined like the skeleton.

## Alternatives considered

| Option | Verdict | Why |
|---|---|---|
| YOLO `sports ball` per frame | baseline | no new model; misses small blurred balls |
| SAM 2 / CoTracker for the ball | no | needs prompts; not built for tiny blurred objects; too heavy on 6 GB |
| A learned tracker for the ball | no | between hits and bounces the ball follows physics; a fitted flight rejects outliers and fills gaps better |
| Racket boxes only (COCO `tennis racket`) | fallback | no training, but gives no face angle or side; used if the RacketVision licence forbids training |
| Racket keypoints from our own labels | no | RacketVision has them at scale |
| One model for ball and racket | no | different sizes and motions; separate models are simpler to swap and evaluate |

## Risks and open questions

- **Licences:** TrackNetV3/V4 and WASB code and weights, and the RacketVision dataset (its licence is not stated where I looked: check the repo). Datasets are used locally only, never redistributed.
- **Disk:** 42 GB free. RacketVision's tennis split and a TrackNet dataset may take a few GB. Download only the tennis part.
- **Training on 6 GB:** a small pose model at 640 px fits with a small batch. If it doesn't converge, use the box-only fallback.
- **Occlusion near contact:** the ball is hidden by the racket or body exactly when it matters most. The fitted flights bridge short gaps; the contact moment itself comes in phase 6 from all three tracks.
- **Domain gap:** RacketVision and TrackNet frames are broadcast; the owner's own footage may differ. The coverage numbers on our clips show it.
- **Question:** one PR with both, or ball first then racket (two PRs)? Proposal: **two PRs**. The ball needs no training; the racket needs a training run and can follow without blocking the ball.

## Acceptance criteria

- [ ] **Spike, in this TLD before any code:** F1 at 4 px for TrackNetV3, V4 and WASB (plus the YOLO baseline) on held-out tennis frames, their GTX 1060 speed, and their licences. The pick is named.
- [ ] **Ball:** the chosen model beats the YOLO baseline on F1; coverage and the number of dropped outliers on our four clips (numbers only).
- [ ] **Racket:** keypoint accuracy (PCK at 10 % of the box) on the RacketVision tennis test split; near-racket coverage on our clips.
- [ ] **Tests (CPU, in CI):**
  - a synthetic flight with outliers and a gap → outliers dropped, gap filled, nothing across a cut or a bounce;
  - a bounce mapped through a known homography to the right metres;
  - the near racket is the one nearest the wrist, and none beyond a forearm;
  - migration 6 keeps every job;
  - the API serves the file and refuses the step before a pose file exists.
- [ ] **Page:** the Ball and Racket layers draw and survive a reload, with no console errors; checked once in the browser.
- [ ] Architecture, roadmap and README updated; CI green.

## Rollout and rollback

Additive: an engine, a file, a step and two layers. Migration 6 rebuilds `jobs` only, so back up the DB first. Rollback: revert, restore the backup, delete `data/objects/`.

## Tasks

- [ ] **Spike:** licences, weights, speed, F1 → pick the ball model; RacketVision licence and size.
- [ ] **PR 1, ball:** `engines/objects/ball.py`, the `objects` step, migration 6, `/objects`, Ball layer, tests.
- [ ] **PR 2, racket:** `make train-racket`, `engines/objects/racket.py`, the file's `racket`, Racket layer, tests.

## Skills

| Task | Skill(s) |
|---|---|
| Spike, model choice, training, evaluation | `mlops` |
| Flights, bounces, near racket, frame sync | `cv-engineer` |
| Migration 6 | `db-manager` |
| Layers, pipeline step | `ui-ux-designer` |
| Review before each PR | `senior-engineer` |
