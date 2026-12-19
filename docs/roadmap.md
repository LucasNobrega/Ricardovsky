# Roadmap

Ricardovsky's goal: **biomechanical analysis of a tennis player's technique from broadcast video.** Find the player's body, racket and ball, know where they are on the court, recognise every stroke and its exact contact moment, then measure the technique.

Updated 2026-12-18. Each phase ships as TLDs and PRs ([index](tld/README.md)); open questions live in [GitHub issues](https://github.com/LucasNobrega/Ricardovsky/issues).

## The whole project

```mermaid
flowchart LR
  subgraph done["Done"]
    P1["1 · Body pose<br/>skeleton, near player, cuts"]
    P2["2 · Web app<br/>library, labelling, pipeline, worker"]
    P3["3 · Strokes v1<br/>rules on the pose, evaluation, stroke sets"]
  end
  subgraph now["Next"]
    P4["4 · Court geometry<br/>camera per shot, metres, near/far"]
  end
  subgraph later["Planned"]
    P5["5 · Ball + racket 2D<br/>tracks, racket side, racket path"]
    P6["6 · Fusion: strokes v2<br/>precise contact, better classes"]
    P7["7 · 3D<br/>ball flight, bounces, 3D body"]
    P8["8 · Biomechanics<br/>technique measures, comparison"]
  end
  P1 --> P3
  P2 --> P3
  P3 --> P4 --> P5 --> P6 --> P7 --> P8
  P4 --> P6
  P4 --> P7
  P6 --> P8
  D[("Labels: more videos,<br/>players, slices")] -.-> P3 & P6
  E["Evaluation: every phase<br/>measured on held-out videos"] -.-> P3 & P4 & P5 & P6 & P7

  classDef doneC fill:#1f6f43,stroke:#3fd27f,color:#fff
  classDef nowC fill:#7a5a00,stroke:#f6c945,color:#fff
  classDef laterC fill:#2b313c,stroke:#6e7787,color:#e8ebf0
  class P1,P2,P3 doneC
  class P4 nowC
  class P5,P6,P7,P8 laterC
```

**You are here:** phases 1 to 3 are done (17 PRs, 13 TLDs). Strokes v1 works on the near player's body alone, and that is its limit. It can't tell which side of the body the racket and ball are on, it confuses the far player with the near one, and it can't see slice from topspin well. **Phase 4, court geometry, is in progress**, because phases 5 to 7 all reuse its coordinates: the court per camera shot, its overlay and hand corrections are in ([TLD-0014](tld/0014-court-geometry.md)), and the near player's feet in metres with near/far by court half ([TLD-0017](tld/0017-player-on-court.md)); the first movement stats are in too ([TLD-0018](tld/0018-movement-stats.md)).

## Progress

| Phase | Status | Shipped / planned | Tickets |
|---|---|---|---|
| 1 · Body pose | ✅ done | YOLO pose + BoT-SORT, near-player stitching across cuts and cross-fades, smoothing, skeleton overlay | [TLD-0006](tld/0006-body-skeleton-overlay.md), #1, #8, #11 |
| 2 · Web app | ✅ done | CI/CD, SQLite, library and player, labelling, Home, upload, pipeline jobs, settings, code structure, worker started by `make deploy` | TLD-[0001](tld/0001-ci-cd.md)–[0005](tld/0005-home-and-labelling-pages.md), [0007](tld/0007-video-pipeline-runs.md)–[0009](tld/0009-architecture-and-code-structure.md), [0013](tld/0013-managed-worker.md) |
| 3 · Strokes v1 | ✅ done | contact at wrist-speed peaks, rules for the class, `make eval-strokes`, stroke sets to keep and compare runs | [TLD-0010](tld/0010-automatic-stroke-classification.md), [TLD-0012](tld/0012-stroke-sets.md) |
| 4 · Court geometry | 🔨 in progress | court lines and net → the camera of each shot; positions in metres; near/far side as a court fact | [TLD-0014](tld/0014-court-geometry.md) (court per shot, overlay, corrections), [TLD-0017](tld/0017-player-on-court.md) (feet in metres, near/far, court map); [TLD-0019](tld/0019-near-player-by-court.md) (pose stitching by court half, #18), [TLD-0021](tld/0021-court-follows-the-camera.md) (the court follows the camera, #23); next: one person across changeovers |
| 5 · Ball + racket 2D | 🔨 in progress | ball track (heatmap model) and bounces in metres, racket keypoints near the racket hand, overlay layers | [TLD-0011](tld/0011-ball-and-racket-tracking.md) (ball, racket) |
| 6 · Fusion: strokes v2 | 🔜 planned | precise contact from pose + ball + racket; class from racket and ball side, racket path; learned model if it beats the rules; learning from corrections | #19 |
| 7 · 3D | 🔜 planned | ball flight and bounces in 3D, ball height at contact; body lifted to 3D | — |
| 8 · Biomechanics | 🔨 started | technique measures per stroke (contact point, swing path, footwork, timing), comparison across strokes and players | [TLD-0018](tld/0018-movement-stats.md) (footwork from the court track: speed, distance, foot moves, split steps, stance and position at contact) |

Two things run through every phase:
- **Labels.** Today: 34 strokes from one player, no slices. A number is only trusted with about 30 labels per class across 3+ videos ([TLD-0010](tld/0010-automatic-stroke-classification.md)). Each phase should come with more labelled videos, other players and backhand slices.
- **Evaluation.** Every model is scored on videos it never saw, and every phase states its gain in numbers in its PR (pose: coverage, jitter; strokes: contact F1, timing error, per-class F1).

## Phases

### 1 · Body pose ✅
The near player's skeleton in every frame: YOLO26m-pose + BoT-SORT, identity stitched across tracker switches, camera cuts and cross-fades, gaps filled and smoothed, drawn over the video. Coverage on the Indian Wells clip went from 25 % (one shot) to 77 % (four shots).

### 2 · Web app ✅
Upload, library, a frame-accurate player, keyboard-first labelling, the pipeline run from the browser, settings in `ricardovsky.toml`, and since TLD-0013 the GPU worker as a service that `make deploy` starts. CI runs the whole suite on every PR.

### 3 · Strokes v1 ✅
Contact = the wrist-speed peak; class from rules on the pose (wrists above the head = serve, gap between the wrists = forehand vs backhand, wrist height change = slice). On the first 2 videos (33 contacts, one player): contact F1 0.83 at ±0.15 s with 62 ms mean timing error; serve 0.97, forehand 0.91, backhand 1.00. **These numbers are optimistic:** the thresholds were tuned on those same videos, and on newer footage the classification is visibly worse. Stroke sets keep every run and the hand labels side by side.

Known limits, each fixed in a later phase:
| Limit | Fixed by |
|---|---|
| strokes of the far player (the track jumps to them; players change ends) | 4: near/far from the court, not box size |
| forehand vs backhand from the wrists alone | 5–6: which side of the body the racket and the ball are |
| slice vs topspin from the wrist | 5–6: the racket's path through contact |
| contact time off by ~1–2 frames | 6: contact from pose + ball + racket together |
| "near the net" (volleys) guessed from pixels | 4: distance to the net in metres |

### 4 · Court geometry 🔨 in progress
The court is a standard object (23.77 × 10.97 m; net 0.914 m at the centre, 1.07 m at the posts), so the world needs no reconstruction: fitting that known model to the lines seen in each camera shot gives the camera.
- detect court lines and keypoints per shot (the camera changes at every cut) ✅ [TLD-0014](tld/0014-court-geometry.md);
- fit the court-to-image homography, then the full camera with the net's height;
- every point gets court coordinates in metres: the players' feet ✅ [TLD-0017](tld/0017-player-on-court.md), later the ball and racket;
- **near/far by court half** ✅: far-half strokes dropped ([TLD-0017](tld/0017-player-on-court.md)), and the pose step never follows anyone on the far half ([TLD-0019](tld/0019-near-player-by-court.md)); one person across changeovers (re-ID) is next;
- an overlay layer with the fitted court, to check it by eye, and hand corrections ✅ [TLD-0014](tld/0014-court-geometry.md);
- the court follows the camera: keyframes every 0.1 s, each shot's drift bounded, the court gliding across a pan ✅ [TLD-0021](tld/0021-court-follows-the-camera.md) (#23).

Exit: the court fits on most frames of every labelled video, far-player strokes drop to zero in `make eval-strokes`.

### 5 · Ball + racket 2D 🔨 in progress
[TLD-0011](tld/0011-ball-and-racket-tracking.md), with one change: its output feeds the stroke classifier.
- **Ball:** a heatmap model (RacketVision's TrackNetV3: background + 4 frames), outliers dropped, short gaps filled, never across a cut; bounces in court metres ✅.
- **Racket:** 5 keypoints per racket (YOLO26-pose fine-tuned on RacketVision tennis, `make train-racket`), the one nearest the racket-hand wrist ✅.
- **What it adds to strokes:** the side of the body where the racket and the ball meet decides forehand vs backhand; the racket's path (high to low, low to high) decides slice vs topspin.

### 6 · Fusion: strokes v2 🔜
Pose, ball and racket together, in court coordinates.
- **Precise contact:** interpolate the three tracks between frames; contact is where the ball's path turns near the racket head, and the wrist-speed peak becomes the fallback. Sub-frame timing matters: one frame is 17–40 ms.
- **Classes:** rules on the new features first, then the small learned model from TLD-0010 stage 2, kept only if it beats the rules on held-out videos.
- **Learning from corrections (#19):** every fixed stroke is recorded, the most common errors are reported, thresholds are re-fitted and the model retrained on corrected sets.

### 7 · 3D 🔜
- the ball's flight as a 3D trajectory (fitted between bounces with the phase 4 camera): bounce points, ball height and speed at contact;
- the body lifted to 3D (a 2D-to-3D pose model), for joint angles that don't depend on the camera.

### 8 · Biomechanics 🔨 started
The goal: per stroke, measures a coach would use, such as contact point in front of the body, swing path, shoulder and hip rotation, knee bend and footwork timing, and comparisons across a player's strokes and between players.

Started early with what needs no 3D ([TLD-0018](tld/0018-movement-stats.md)): footwork from the feet on the court. Per video: distance, top speed, foot moves, time per zone. Per stroke: position and stance at contact, the path from the start, and the split step's timing. Shown on the Court map.

## Earlier roadmap

This roadmap reorders the first one after phase 3 showed what limits the stroke classification:

| Before | Now |
|---|---|
| 1 Body stick figure | 1 Body pose |
| 2 Feet keypoints + better smoothing | moved into 7–8, when footwork is measured |
| 3 Racket: detection, keypoints, point tracking | 5 (detection), keypoints later in 5–6 |
| 4 Web app | 2 Web app |
| 5 Evaluation: PCK/OKS, coverage, jitter | runs through every phase |
| 6 World/3D: court homography, 2D to 3D | split: 4 (court) and 7 (3D) |
| — | 3 Strokes v1, 6 Strokes v2 (from TLD-0010's proposed "phase 7") |
