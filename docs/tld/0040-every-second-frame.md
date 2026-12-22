# TLD-0040: Measure every second frame of a fast video

**Status:** Implemented · **Date:** 2026-12-23 · **PR:** [#143](https://github.com/LucasNobrega/Ricardovsky/pull/143)

## Goal
The pipeline should be about 10x faster on the GTX 1060. Frames at 50 or 60 fps are 80 % of the library, and the `baseline` pipeline measured all of them: `[pose] max_fps = 30` ([TLD-0034](0034-pose-stride.md)) only applied to `motion`. This is the first of three steps. Next: [smaller networks](https://github.com/LucasNobrega/Ricardovsky/issues/141), then [ball and racket only where there is play](https://github.com/LucasNobrega/Ricardovsky/issues/142).

## Design
- One frame in k is measured, k = round(fps / `max_fps`), for the pose, the hands, the ball and the racket of the `baseline` pipeline: 2 at 50 and 60 fps, 1 at 30 and below. `max_fps = 0` measures every frame, as before.
- A skipped frame is the point on the straight line between the measurements just before and after it (`engines/between.py`). It stays empty when either is missing, across a cut, or when they are too far apart to be the same person, ball or racket.
- **The ball net still reads consecutive frames**, as it was trained. It only answers less often, so a measured frame is exactly what it was.
- **Estimates stay apart from measurements**, with the marks the files already had: the pose's `raw` is null there, the ball is in `ball_fill` without a confidence, the racket is `tracked`. `params.stride` is k. The stroke spotters already ignore a `tracked` racket.
- The page says "Estimated frame" when paused on one. Nothing is marked while playing, or it would flicker.
- The `motion` pipeline is unchanged: its ball flights need every frame.

## Results
**Speed**, one 10 s clip at 1080p and 60 fps, all steps: 156 to 89 ms per frame of video (94 to 53 s), 1.8x.

**Measured frames** are identical to a full-rate run: pose, ball and racket.

**Estimated frames:**

| | Full rate | Estimated from both neighbours |
|---|---|---|
| Joints, torso lengths from full rate (2 videos at 60 fps) | | p95 0.006, wrists p95 0.012 |
| Strokes matched to labels (4 videos at 60 fps, pose only) | 310 of 370 | 310 of 370 |
| Ball F1 on human labels (16 RacketVision test clips, 800 frames) | 0.928 | 0.881 |
| Ball recall / precision | 0.902 / 0.956 | 0.834 / 0.935 |
| Racket points within 0.1 of its size (172 labelled rackets) | 0.828 | 0.771 |

The ball and racket clips include some at 25 and 30 fps, where neighbours are twice as far apart and the setting never applies.

## Cost
The ball is lost on more of the skipped frames: a neighbour is missing, or the ball turned between them. A contact read from the ball can land one frame (17 ms) off. Not measured: no labelled 60 fps video has a ball file yet.

## Acceptance criteria
- [x] a 60 fps clip takes clearly less time from pose to strokes
- [x] measured frames are identical to a full-rate run
- [x] estimates are marked in the files and on the page
- [x] `max_fps = 0` gives every frame, and 25 or 30 fps videos do not change
