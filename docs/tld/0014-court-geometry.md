# TLD-0014: Court geometry (court per camera shot, overlay, hand corrections)

**Status:** Approved · **Date:** 2026-12-18 · **PR:** —

## Goal

Find the tennis court in every camera shot of a video, draw it over the video so the owner can judge it, and let the owner move its points when they are wrong. This is the first step of [roadmap](../roadmap.md) **phase 4**: every later phase (near/far side, ball and racket in metres, 3D) maps image pixels to the court through it.

## Scope

**In:**
- a `court` pipeline step: cut the video into camera shots, find the court's 14 keypoints in each shot, store them;
- the court model (ITF dimensions) in one place;
- a **Court** overlay layer on the Labelling page: the court lines and keypoints of the shot on screen;
- **hand corrections:** drag a keypoint, the court re-fits to it; place a court in a shot where none was found; remove a wrong one; reset a shot to the automatic fit.

**Out:**
- the full camera (net height, 3D): a later phase 4 ticket; this one fits the ground plane only (a homography);
- using the court for strokes (near/far side, #18): the next ticket, measured with `make eval-strokes`;
- a camera that moves inside a shot: one fit per shot;
- court-level and side views with no line in sight: the shot gets no court, and the owner can place one.

## Design

```mermaid
flowchart LR
  V[video] --> C[cuts: colour histogram<br/>jump between frames] --> S[shots]
  V --> F[fit every 2 s and at each cut:<br/>white-line mask, Hough lines,<br/>line pairs → homography, score] --> B[best fit per shot]
  S --> B --> DB[(court_shots:<br/>auto and edited keypoints)]
  DB --> API[GET /api/videos/id/court] --> UI[Court layer:<br/>lines, handles]
  UI -->|drag, place, remove, reset| PUT[PUT /api/court-shots/id] --> DB
```

**Court model** (`shared/court.py`, stdlib): metres, origin at the centre of the net, x to the right, y towards the far baseline. 14 keypoints: the 4 doubles corners, the 4 singles corners, the 4 service-line ends and the 2 T points. 9 lines join them: 2 baselines, 4 sidelines, 2 service lines, the centre service line. The engine gets it from the worker as an argument, since `engines/` imports no project package.

**Automatic fit** (`engines/court/`, OpenCV + numpy, no model weights; after Farin et al., "Robust camera calibration for sport videos using court models", 2004):
1. **Shots:** a jump in the colour histogram between two frames is a cut.
2. **White lines:** a pixel is on a line when it is bright and brighter than the pixels a line-width away on both sides, horizontally or vertically. That keeps thin bright lines and drops large bright areas (shirts, ads).
3. **Lines:** probabilistic Hough on that mask, collinear segments merged, split into roughly horizontal (baselines, service lines) and the rest (sidelines, centre line).
4. **Hypotheses:** every pair of image horizontals × every pair of image sidelines, matched in order to every pair of model horizontals × model sidelines. Each gives 4 points and a homography.
5. **Score:** project the 9 model lines and count how many of their sample points land on white pixels, minus a penalty for those that don't. The best hypothesis wins if enough of its lines are on white; otherwise the frame has no court.
6. **Per shot:** fits run every 2 s and on the first frame of each shot; each shot keeps its best-scoring fit.

**Storage: DB migration 5** (`shared/schema-5-court.sql`): user corrections are labels, so they live in the DB like strokes.
- `court_shots (id, video_id → videos ON DELETE CASCADE, start_frame, end_frame, auto, keypoints, pinned, score, edited)`. `auto` and `keypoints` are JSON lists of 14 `[x, y]` in source pixels, or NULL (no court). `keypoints` is what is shown and used; `auto` keeps the automatic fit so a shot can be reset. `pinned` lists the points the owner placed. `UNIQUE (video_id, start_frame)`.
- `jobs` is rebuilt once more for its `CHECK`: `step IN ('pose', 'strokes', 'court')`.
- A re-run replaces the shots the owner never edited and keeps the edited ones.

**Hand corrections** (the app image has OpenCV, so the fit runs server-side):
- `PUT /api/court-shots/{id}` with the 14 points and the pinned ones. The server fits the homography: from the pinned points alone when there are 4 or more, else from all 14 with the pinned ones weighted 10×. It stores the 14 points re-projected from that fit, so the court stays a consistent court.
- `POST /api/court-shots/{id}/place` puts a default court in the frame to start from; `/reset` restores `auto`; `PUT` with `keypoints: null` removes the court.

**Labelling page:**
- Pipeline step **Court** (Run / Re-run, progress, Cancel) between Body pose and Racket.
- Layer **Court** beside Skeleton (first-visit default `[ui] layers.court`). Court lines in their own colour over a dark outline, keypoints as dots; a line under the video names the shot: frames, auto or edited, fit score.
- **Edit court** turns the court canvas into a pointer target: drag a dot, release, the court re-fits; pinned dots are filled, the others hollow (not colour alone). **Place court**, **Remove**, **Reset to auto** act on the shot on screen. While editing, clicks don't play or pause the video.

## Alternatives considered

| Option | Verdict | Why |
|---|---|---|
| Line detection + model fitting (Farin) | **chosen** | no weights or licences, well understood, every step visible; good on the broadcast main camera |
| A pretrained court keypoint network (e.g. TennisCourtDetector, 14-point heatmaps) | later, if needed | weights and licence to check, a new model to host; worth it if the classic fit fails often on our footage |
| Fit every frame | no | the main camera barely moves inside a shot; one fit per shot is cheaper and stable |
| Court results in a file like the pose | no | hand corrections are labels and belong with the strokes in the DB; a file would race between the worker and the app |
| Re-fit in the browser | no | needs homography maths in JS; the app already has OpenCV |

## Risks and open questions

- **Footage variety:** close-ups, replays and crowd shots get no court (right). The court-level practice video may have the near baseline out of the frame; the service lines can still anchor it, or the owner places it.
- **Panning inside a shot** makes one fit per shot drift at the ends of the shot. Measured on our videos; per-frame refinement is the upgrade.
- **Cross-fades** may not be seen as cuts: the shot after a fade then inherits the court of the one before. Visible on the overlay, fixable by hand.
- **Speed:** every frame is decoded once (like the pose step); fits run every 2 s.

## Acceptance criteria

- [ ] Synthetic test: a court drawn with a known homography on a noisy frame is found, every keypoint within 3 px; a frame without a court gives none; two different scenes give one cut at the right frame.
- [ ] Migration 5 on a v4 DB keeps every job and accepts `court`; the court table cascades with its video.
- [ ] API tests: the court of a video; an edit with 4 pinned points reproduces them exactly and moves the others consistently; place, remove, reset; bad bodies → 422.
- [ ] Worker test: the court step on a synthetic video stores its shots; a re-run keeps an edited shot.
- [ ] On the owner's videos: share of shots and of frames with a court, and the fit scores, as numbers in the PR.
- [ ] Labelling page, checked once in the browser: the Court layer, its shot line, drag-and-refit, place, remove, reset, the Court step.
- [ ] `docs/architecture.md`, `docs/roadmap.md`, README. CI green.

## Rollout and rollback

Migration 5 rebuilds `jobs` and adds a table: back up `data/ricardovsky.db`, deploy, run Court on a video. Rollback: revert and restore the backup.

## Tasks

- [ ] A: court model, engine (cuts, white lines, Hough, fit), synthetic tests.
- [ ] B: migration 5, worker step, API, tests.
- [ ] C: Pipeline step, Court layer, editing.
- [ ] D: numbers on the owner's videos, docs, review, PR.

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| A | `cv-engineer` | inline / `court` |
| B | `db-manager` | inline / `court` |
| C | `ui-ux-designer` | inline / `court` |
| D | `senior-engineer` | inline / `court` |
