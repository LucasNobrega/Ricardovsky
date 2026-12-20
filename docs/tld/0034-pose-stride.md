# TLD-0034: Pose on every k-th frame of a fast video

**Status:** Approved · **Date:** 2026-12-20 · **PR:** this branch

## Goal
Body pose runs YOLO on every frame. The slow-motion compilations are 60 fps at 1080p–1440p, and posing five of them took about 4.5 h on the GTX 1060. The stroke network reads 25 fps (TLD-0031), so most of that work is thrown away.

## Design
- `[pose] max_fps = 30` (0 = every frame): pose runs on every k-th frame, with k = round(fps / max_fps). A 60 or 50 fps video gets k = 2, and 30 or 25 fps gets k = 1, so the change is confined to fast videos.
- `YoloPoseEstimator.track(video, progress, stride)` passes `vid_stride=k` to ultralytics. Its boxes and keypoints are indexed by sample.
- `PosePipeline.run` stitches on the samples at fps / k, so the tracker, the stitcher and their seconds are unchanged. The picks' frames become samples, and the court lookup gets frames back. The result is spread to the frames: `raw` holds the samples, NaN between them.
- The smoother already fills gaps up to `max_gap_s` (0.25 s), so `smooth` has every frame. A frame between the last sample of one id and the first of the next stays unseen: the smoother never crosses a cut.
- Contract v1 is unchanged: still one entry per frame. `params.stride` records k.
- The frame count is the metadata's when it agrees with the samples. Otherwise up to k − 1 trailing frames stay unseen.

## Out
- Interpolating `raw`: it stays the model's own output.
- Other steps: the ball needs consecutive frames (TrackNet), and racket and court are cheap next to pose.

## Acceptance criteria
- [x] a 60 fps clip is posed in clearly less time at k = 2: 143 s against 353 s
- [x] its smoothed keypoints stay close to every-frame pose: median error 0.002 torso lengths
- [x] `tests.test_pose` `test_stride`: samples spread to frames, the gaps filled, a pick and a switch on the right frames; k = 1 at 30 fps

## Results
A 10 s, 60 fps, 1080p cut of the forehand compilation, posed on the CPU (the GPU was busy):

| | Every frame | 1 in 2 (k = 2) |
|---|---|---|
| Time | 353 s | **143 s** (2.5× faster) |
| Frames with the player | 599 / 600 | 299 / 300 posed, the rest filled |
| Joint error vs every frame, torso lengths | | median 0.002, p95 0.009 (about 2 px) |
| Wrists | | median 0.004, p95 0.018, max 0.08 |
| Stroke net, per-frame probability | | mean change 0.0015, max 0.11 |
| Hybrid's strokes | forehand 1.72 s, forehand 9.97 s | forehand 1.72 s, forehand 9.95 s |

It is faster than 2× because the skipped frames are only grabbed, never converted or posed. On the GPU the gain will be smaller, since there decoding is a larger share of the time.
