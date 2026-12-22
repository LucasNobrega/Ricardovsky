# TLD-0014: Court geometry (court per camera shot, overlay, hand corrections)

**Status:** Implemented · **Date:** 2026-12-18 · **PR:** #21

## Goal

Find the tennis court in every camera shot of a video, draw it over the video so the owner can judge it, and let the owner move its points when they are wrong. This is the first step of [roadmap](../roadmap.md) **phase 4**: every later phase (near/far side, ball and racket in metres, 3D) maps image pixels to the court through it.

## Scope

**In:**
- a `court` pipeline step: cut the video into shots (stretches where the camera holds still), find the court's 14 keypoints in each, store them;
- the court model (ITF dimensions) in one place;
- a **Court** overlay layer on the Labelling page: the court lines and keypoints of the shot on screen;
- **hand corrections:** drag a keypoint, the court re-fits to it; place a court in a shot where none was found; remove a wrong one; reset a shot to the automatic fit.

**Out:**
- the full camera (net height, 3D): a later phase 4 ticket; this one fits the ground plane only (a homography);
- using the court for strokes (near/far side, #18): the next ticket, measured with `make eval-strokes`;
- a court for every single frame of a moving camera: keyframes every 0.5 s (now 0.1 s, each compared with its shot's first), so a pan becomes a run of short shots;
- court-level and side views with no line in sight: the shot gets no court, and the owner can place one.

## Design

```mermaid
flowchart LR
  V[video] --> C[cuts: colour histogram<br/>jump between frames]
  V --> K[keyframe every 0.5 s and after each cut:<br/>follow the previous court, else full search]
  C --> K --> S[shots: a cut, or the court moving<br/>more than 1 % of the width, starts one]
  S --> DB[(court_shots:<br/>auto and edited keypoints)]
  DB --> API[GET /api/videos/id/court] --> UI[Court layer:<br/>lines, handles]
  UI -->|drag, place, remove, reset| PUT[PUT /api/court-shots/id] --> DB
```

**Court model** (`shared/court.py`, stdlib): metres, origin at the centre of the net, x to the right, y towards the far baseline. 14 keypoints: the 4 doubles corners, the 4 singles corners, the 4 service-line ends and the 2 T points. 9 lines join them: 2 baselines, 4 sidelines, 2 service lines, the centre service line. The engine gets it from the worker as an argument, since `engines/` imports no project package.

**Automatic fit** (`engines/court/`, OpenCV + numpy, no model weights; after Farin et al., "Robust camera calibration for sport videos using court models", 2004):
1. **Shots:** a jump in the colour histogram between two frames is a cut.
2. **White lines:** a pixel is on a line when it is bright and brighter than the pixels a line-width away on both sides, horizontally or vertically. That keeps thin bright lines and drops large bright areas (shirts, ads).
3. **Lines:** probabilistic Hough on that mask, collinear segments merged, split into roughly horizontal (baselines, service lines) and the rest (sidelines, centre line).
4. **Hypotheses:** every pair of image horizontals × every pair of image sidelines, matched in order to every pair of model horizontals × model sidelines. Each gives 4 points and a homography.
5. **Plausible:** the court as a camera behind the near baseline sees it: convex, far baseline above and narrower than the near one, big enough. A court squashed onto the net tape or one line also lies on white pixels; this rules it out.
6. **Score:** project the 9 model lines; the image length on line pixels minus half the length off them (each sample counts its spacing to the next, capped, so a tiny court or a line running far off-frame does not dominate). The best wins if 75 % of its in-frame lines are on white and they add up to 1.5 frame widths; then each line is re-fitted to its pixels and the court to their crossings (sub-pixel).
7. **Follow:** keyframes every 0.5 s. A keyframe first re-fits the previous keyframe's court to the line pixels near it (cheap, and consistent from one keyframe to the next); the full search runs only when that fails or after a cut.
8. **Shots:** a cut, or a court that moved more than 1 % of the frame width (median over its points) between two keyframes, starts a new shot, halfway between them. A shot keeps its best keyframe. A still camera is one shot; a panning one is a shot per keyframe gap. (The first design had one fit per cut-to-cut shot: the broadcast cameras pan and zoom inside a shot, so that court was wrong for most of it.)

**Storage: DB migration 5** (`shared/schema-5-court.sql`): user corrections are labels, so they live in the DB like strokes.
- `court_shots (id, video_id → videos ON DELETE CASCADE, start_frame, end_frame, auto, keypoints, pinned, score, edited)`. `auto` and `keypoints` are JSON lists of 14 `[x, y]` in source pixels, or NULL (no court). `keypoints` is what is shown and used; `auto` keeps the automatic fit so a shot can be reset. `pinned` lists the points the owner placed. `UNIQUE (video_id, start_frame)`.
- `jobs` is rebuilt once more for its `CHECK`: `step IN ('pose', 'strokes', 'court')`.
- A re-run replaces the shots the owner never edited and keeps the edited ones.

**Hand corrections** (the app image has OpenCV, so the fit runs server-side):
- `PUT /api/court-shots/{id}` with the 14 points and the pinned ones. The server fits the homography: from the pinned points alone when there are 4 or more, else from all 14 with the pinned ones weighted 100× (a dragged point lands within about a pixel of the drop). It stores the 14 points re-projected from that fit, so the court stays a consistent court.
- `POST /api/court-shots/{id}/reset` restores `auto`; where the step found none, it puts a default court in the frame to drag into place (Place court). `PUT` with `keypoints: null` removes the court.

**Labelling page:**
- Pipeline step **Court** (Run / Re-run, progress, Cancel) between Body pose and Racket.
- Layer **Court** beside Skeleton (first-visit default `[ui] layers.court`). Court lines in their own colour over a dark outline, keypoints as dots; a line under the video names the shot: frames, auto or edited, fit score.
- **Edit court** turns the court canvas into a pointer target and pauses the video: drag a dot, release, the court re-fits; pinned dots are filled, the others hollow (not colour alone). **Place court**, **Remove court**, **Reset to auto** act on the shot on screen. While editing, clicks don't play or pause the video.

## Alternatives considered

| Option | Verdict | Why |
|---|---|---|
| Line detection + model fitting (Farin) | **chosen** | no weights or licences, well understood, every step visible; good on the broadcast main camera |
| A pretrained court keypoint network (e.g. TennisCourtDetector, 14-point heatmaps) | later, if needed | weights and licence to check, a new model to host; worth it if the classic fit fails often on our footage |
| Fit every frame | no | the main camera barely moves inside a shot; one fit per shot is cheaper and stable |
| Court results in a file like the pose | no | hand corrections are labels and belong with the strokes in the DB; a file would race between the worker and the app |
| Re-fit in the browser | no | needs homography maths in JS; the app already has OpenCV |

**Addendum: the net (#24, 2026-12-19).** `GET /court` gives each shot a `net`, computed from its current keypoints, so it follows every edit:
- **The division under the net:** the ground line at y = 0 across the doubles court, through the homography; drawn dashed.
- **The net:** a full camera from the homography. With square pixels and the principal point at the image centre, the focal length is the one unknown; the court's two axes must leave the camera at right angles and with equal length (Zhang), solved together by least squares. The posts and the tape (1.07 m at the ends, 0.914 m at the centre, a parabola between) are projected through it; drawn solid in white. On the owner's shots: a camera for 91 of 92, focal lengths 0.8–1.4 image widths, steady within a video.
- **Its ends span the doubles court**, not the ITF post position 0.914 m outside it: on the US Open clip the visible net ends sit near the doubles lines (singles sticks or posts vary by venue).
- Checked on a hand-corrected US Open shot: tape centre within 2 px of the real one, the ends' height within 5 px. On a wrong fit the net shows it at once (too high or too wide), which helps spot the court errors of #22.

**Addendum: cameras low behind the baseline (#27, 2026-12-23).** There the sidelines lie only 14 to 25° from the baselines in the picture. The lines were split into two directions at 25°, so sidelines and baselines fell into one group, the right court was never tried, and a wrong one (lamp posts as sidelines, the tape as a far line) was all that was left to score.
- **Both ways:** a line 10 to 25° from the strongest one is now in both groups (`apart`; 25 is the old split), and the score decides.
- **A camera must see it so** (`camera`; false is the old check): the best focal length must leave the court's axes at right angles and equal scale, and the camera must not be low over the court or within 2.5 m behind a baseline. The second rule is for the near baseline taken as the service line: the court's missing near end is then out of the picture and costs no score. Of the 2,072 courts stored by then it refuses 24, all wrong by eye; the right ones have their camera 6 m or more behind the baseline.
- **The occlusion band of #27 was not needed:** with the right court among the candidates it scores 0.8 to 0.99, the far lines seen through the net or not.

## Risks and open questions

- **Footage variety:** close-ups, replays and crowd shots get no court (right). The court-level practice video may have the near baseline out of the frame; the service lines can still anchor it, or the owner places it.
- **The net tape as the far baseline.** From a low camera behind the baseline the far lines are seen through the net mesh and are faint, while the tape is bright: the fit can put the far baseline on the tape with the near half right. It is a valid view of a court from another camera height (the implied focal length and right angle check out), so geometry can't reject it. Fix by hand (drag the far corners); the upgrade is a pretrained court-keypoint network (see Alternatives).
- **Panning:** a moving camera gives many short shots, each corrected on its own; per-frame interpolation between keyframes is the upgrade if that matters for the owner's own (static) footage.
- **Cross-fades** may not be seen as cuts; the court moving still splits the shot.
- **Speed:** every frame is decoded once (like the pose step); a full search costs about 0.4 s, a followed keyframe much less.
- **Keyboard:** dragging is pointer-only; a keyboard way to move a point is left for later (desktop tool, one owner).

## Acceptance criteria

- [x] Synthetic test: a court drawn with a known homography on a noisy frame is found, every keypoint within 3 px; a frame without a court gives none; a clip with a pan and a cut gives three shots at the right frames.
- [x] Migration 5 on a v4 DB keeps every job and accepts `court`; the court table cascades with its video.
- [x] API tests: the court of a video; an edit with 4 pinned points reproduces them exactly and moves the others consistently; place, remove, reset; bad bodies → 422.
- [x] Worker test: the court step on a synthetic video stores its shots; a re-run keeps an edited shot.
- [x] On the owner's videos: share of shots and of frames with a court, and the fit scores, as numbers in the PR.
- [x] Labelling page, checked once in the browser: the Court layer, its shot line, drag-and-refit, place, remove, reset, the Court step.
- [x] `docs/architecture.md`, `docs/roadmap.md`, README. CI green.

## Rollout and rollback

Migration 5 rebuilds `jobs` and adds a table: back up `data/ricardovsky.db`, deploy, run Court on a video. Rollback: revert and restore the backup.

## Tasks

- [x] A: court model, engine (cuts, white lines, Hough, fit), synthetic tests.
- [x] B: migration 5, worker step, API, tests.
- [x] C: Pipeline step, Court layer, editing.
- [x] D: numbers on the owner's videos, docs, review, PR.

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| A | `cv-engineer` | inline / `court` |
| B | `db-manager` | inline / `court` |
| C | `ui-ux-designer` | inline / `court` |
| D | `senior-engineer` | inline / `court` |
