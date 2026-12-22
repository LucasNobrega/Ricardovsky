# TLD-0043: Run every step of a video, or of several, in one action

**Status:** Implemented · **Date:** 2026-12-23 · **Issue:** [#147](https://github.com/LucasNobrega/Ricardovsky/issues/147) · **PR:** [#148](https://github.com/LucasNobrega/Ricardovsky/pull/148)

## Goal
Queue the whole pipeline of a video, or of the videos chosen on Home, with one click. Preparing 13 videos for one night took a script posting 40 jobs.

## Scope
**In:** Run all for the open video, the same for several videos on Home, a rough total time, Cancel all queued, and what follows a step that fails.

**Out:** a scheduler, priorities, reordering, choosing steps one by one (the panel's own buttons do that), running only what is missing, a DB change.

## Design

```text
Strokes page, Pipeline panel                    Home, over the videos table
[ ] Find the court first  [Run all steps]       [ ] Find the court first  [Run all steps on 3 videos]
1 video, 3 steps, about 25 min.                 3 videos, 9 steps, about 1.5 h.
Replaces the earlier Body pose.                 Replaces the earlier Body pose (2 videos).

Running: Body pose of match.mp4, 43 %. Queue: 26 steps on 9 videos. Time left: about 8 h.  [Cancel all queued]
```

- **Order:** Court if ticked, Body pose, Ball and racket, Strokes, then the next video. The worker already takes the oldest job first, so the order of the rows is the order of the runs. One request adds them all, in one transaction.
- **Court is a box, not ticked.** Body pose uses a court already found, and the step is slow where there is none to find. The time shown changes with the box.
- **What is replaced is said next to the button,** and read with it by a screen reader. There is no dialog, like the panel's Re-run.
- **A video with a step already queued or running is left out** and counted. Its new steps would run after old ones, in the wrong order.
- **The time** is the video's length times the pace of each step in its last 10 finished runs. It ignores the size and frame rate, so it is rough. A step that never ran gives no time.
- **Cancel all queued** stops nothing that is running. It asks first, since it covers every video.

### When a step fails
Today the queue goes on: Ball and racket and Strokes run on the pose file of an earlier run, and nothing says so.

Now a step that ends without a result cancels the queued steps of that video that read it. They show "cancelled: Body pose failed". Other videos go on.

| Ends failed or cancelled | Also cancelled | Why |
|---|---|---|
| Court | nothing | Body pose works without it |
| Body pose | Ball and racket, Strokes | both read the pose file |
| Ball and racket | Strokes | it reads the ball file, and would take an old one |
| Strokes | nothing | last |

- The rule sits where a job ends (`JobRepo`), so it also covers steps queued one by one, a Cancel, and a worker restarted in the middle of a job.
- Ball and racket can be queued without a pose file while Body pose is queued or running. The rule above covers the case where that pose fails.

### API
| Route | |
|---|---|
| `POST /api/jobs` `{video_ids, court}` | queues; `201 {queued, skipped: [video id]}` |
| `GET /api/jobs` | `{worker_online, jobs, pace}`: what is queued or running, and seconds of work per second of video for each step |
| `POST /api/jobs/cancel` | `{cancelled}`: how many queued jobs it cancelled |

## Alternatives
- **The page posts one job at a time:** no new route, but a closed tab leaves half a queue, and the script did exactly this.
- **Mark the later steps failed instead of cancelled:** they never ran, and one failure would show as three.
- **A run id on the jobs, or a link to the job they wait for:** needs a DB change. The video, the step and the order of the ids already say it.

## Acceptance criteria
- [x] one click queues the steps in order, with no pose file yet
- [x] several videos from Home, with the count and a rough time
- [x] results to be replaced are named before starting
- [x] a failed or cancelled Body pose cancels what reads it, and says why
- [x] Cancel all queued leaves the running job alone
