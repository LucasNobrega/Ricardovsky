# Roadmap

**Ricardovsky: record your tennis, get a coach's eye on it.** A player records a practice or a match on a phone, or on two phones, and uploads it. Ricardovsky finds the court, the ball, both players' bodies and rackets, and recognises every stroke. The player can correct any of it. It then shows them how they move, how they swing, how their match went, and how they compare with a reference player. In the long term it gives conclusions and concrete tips.

Updated 2026-12-19. Each phase ships as TLDs and PRs ([index](tld/README.md)); open questions live in [GitHub issues](https://github.com/LucasNobrega/Ricardovsky/issues).

## Who it is for

| User | What they want | What sells it |
|---|---|---|
| **Club player** (the main user) | "Why do I lose these points? Is my forehand getting better?" | an automatic report after every session; progress over weeks |
| **Junior and parent** | to see development, and to have something to show a coach or a college | progress dashboards, highlight clips, shareable stroke comparisons |
| **Coach** | the same analysis for 20 students, without filming and scrubbing by hand | one place per student, notes on frames, side-by-side strokes |
| **Club or academy** | a feature for members: courts that record themselves | fixed cameras on a court, sessions recorded automatically (later) |

## How it is filmed: one video or several of the same scene

The product starts with **one phone behind a baseline**, because that is what everyone has. Some measures need a second view. A **session** groups several videos of the same scene, filmed at the same time from different places (phase 12). Each camera already maps to the same court in metres (phase 4), so their tracks combine.

| Setup | What it adds | What it still can't do |
|---|---|---|
| **B:** one back view (behind one baseline, raised) | the court, the near player's body and feet, the ball in 2D, bounces in metres, strokes, movement | the far player's body in detail; the ball's height; how far in front of the body contact is |
| **BB:** a back view from each end | both players seen up close: each is the near player of one camera; match stats for both | the ball's height is still a guess |
| **BS:** back view plus side view (at the net post or the side fence) | the ball and the body triangulated, so true 3D: contact height and depth, racket drop, swing plane, net clearance | the far player, unless a third camera |
| **S:** one side view | swing shape, contact in front of the body, the ball rising or falling | the court only in part; movement across the court poorly |

Combining two videos needs:
- **time sync:** match the sharp sound of each hit across the two audio tracks (or a clap at the start), with the ball's hit events as a check;
- **one court frame:** each camera's court gives its camera, so the same point seen twice can be triangulated;
- **fusion:** per player, the best view for each measure. Body from the camera they're near, ball height from the side camera.

## The whole project

```mermaid
flowchart LR
  subgraph found["Foundation"]
    P1["1 · Body pose"]:::done
    P2["2 · Web app"]:::done
    P3["3 · Strokes v1"]:::done
    P4["4 · Court geometry"]:::done
    P5["5 · Ball + racket 2D"]:::now
  end
  subgraph core["Product core: 2D, one camera"]
    P6["6 · Real footage"]:::next
    P7["7 · Both players"]:::next
    P8["8 · Movement v2"]:::next
    P9["9 · Rallies + match stats"]:::later
    P10["10 · Strokes v2: fusion"]:::later
    P11["11 · Swing metrics 2D"]:::later
  end
  subgraph depth["Depth: several cameras, 3D"]
    P12["12 · Sessions: several videos"]:::later
    P13["13 · Ball in 3D"]:::later
    P14["14 · Body in 3D + comparison"]:::later
    P17["17 · Wrist sensor: a watch app"]:::later
  end
  subgraph prod["Insight and product"]
    P15["15 · Reports, progress, tips"]:::later
    P16["16 · Platform"]:::later
  end
  P1 & P2 --> P3
  P1 --> P4 --> P5
  P4 --> P6
  P1 & P4 --> P7
  P4 & P5 --> P8
  P5 & P7 & P3 --> P9
  P5 & P6 --> P10
  P5 & P10 --> P11
  P4 --> P12
  P9 --> P13
  P12 -.->|triangulated| P13
  P12 -.->|triangulated| P14
  P10 & P11 --> P14
  P8 & P9 & P11 --> P15
  P14 -.-> P15
  P6 --> P16
  P10 --> P17
  P17 -.->|contact, speed| P11
  P17 -.-> P15

  classDef done fill:#1f6f43,stroke:#3fd27f,color:#fff
  classDef now fill:#7a5a00,stroke:#f6c945,color:#fff
  classDef next fill:#22476b,stroke:#5aa8f0,color:#fff
  classDef later fill:#2b313c,stroke:#6e7787,color:#e8ebf0
```

**You are here:** the foundation is almost done. Body pose, the web app, strokes v1 and the court are in. The ball is in, and the racket's weights finish training tonight. **Next comes the product core:** run it on real player footage instead of broadcast (6), track both players (7) and finish the movement metrics (8). These three need nothing new, and they turn the analysis into something a club player would recognise.

## Progress

| Phase | Status | Needs | Shipped / planned | Tickets |
|---|---|---|---|---|
| 1 · Body pose | ✅ done | — | YOLO pose + BoT-SORT, near-player stitching across cuts, smoothing, skeleton overlay | [TLD-0006](tld/0006-body-skeleton-overlay.md), #1, #8, #11 |
| 2 · Web app | ✅ done | — | CI/CD, SQLite, library, player, labelling, upload, pipeline jobs, settings, worker service, videos on their own disk | TLD-[0001](tld/0001-ci-cd.md)–[0005](tld/0005-home-and-labelling-pages.md), [0007](tld/0007-video-pipeline-runs.md)–[0009](tld/0009-architecture-and-code-structure.md), [0013](tld/0013-managed-worker.md), [0015](tld/0015-object-oriented-structure.md), [0020](tld/0020-videos-folder.md) |
| 3 · Strokes v1 | ✅ done | 1 | contact at wrist-speed peaks, class by rules, `make eval-strokes`, stroke sets | [TLD-0010](tld/0010-automatic-stroke-classification.md), [TLD-0012](tld/0012-stroke-sets.md) |
| 4 · Court geometry | ✅ done | 1 | court per shot, camera, metres, near/far by court half, corrections, the court following the camera | [TLD-0014](tld/0014-court-geometry.md), [0017](tld/0017-player-on-court.md), [0019](tld/0019-near-player-by-court.md), [0021](tld/0021-court-follows-the-camera.md); left: #27, #22, #28 |
| 5 · Ball + racket 2D | 🔨 in progress | 4 | ball track and bounces in metres ✅; racket keypoints (weights training) | [TLD-0011](tld/0011-ball-and-racket-tracking.md) |
| 6 · Real footage | 🔨 in progress | 4 | own recordings as the test set, a capture guide ✅, court-level and phone cameras ✅ (crowds #54), picking the player ✅, skipping dead time ✅, a shaky camera | [TLD-0023](tld/0023-pick-the-player.md), [TLD-0024](tld/0024-trim-dead-time.md), [TLD-0025](tld/0025-capture-guide.md), #49–#53, #22, #28 |
| 7 · Both players | 🔨 in progress | 1, 4 | the far player's pose ✅, shown near / far / both; one identity per person across changeovers | [TLD-0022](tld/0022-both-players.md), #43 |
| 8 · Movement v2 | 🔜 next | 4, 5 | split-step width, steps to the ball, reaction time, median speed, a view without the video | — |
| 9 · Rallies + match stats | 🔜 planned | 3, 5, 7 | rallies and points from the ball's hits and bounces; serve %, in/out, placement, speeds, coverage | — |
| 10 · Strokes v2: fusion | 🔨 in progress | 5, 6, labels | precise contact and classes from pose + ball + racket ✅; the racket tracked through the swing ✅; live labelling ✅; a learned spotter on the pose ✅ built, off: it loses to fusion at 210 strokes, names the type better (96% vs 59% on Ferrer); the hybrid ✅ (fusion's strokes, the net's types: 145/151 right on Ferrer); next: the rules' "when" as the net's input, more labelled videos | [TLD-0016](tld/0016-strokes-v2-fusion.md), [TLD-0028](tld/0028-racket-tracking.md), [TLD-0030](tld/0030-live-stroke-labelling.md), [TLD-0031](tld/0031-learned-stroke-spotter.md), [TLD-0033](tld/0033-hybrid-stroke-spotter.md), #40, #19 |
| 11 · Swing metrics 2D | ✅ done | 5, 10 | the motion model: the chain's angles and angular speeds, phases, sequencing, racket drop, finish, head speed (in the picture), lag, contact relative to the body | [TLD-0029](tld/0029-motion-model.md) |
| 12 · Sessions: several videos | 🔜 planned | 4 | videos of one scene grouped, synced by sound, one court frame, fused tracks | — |
| 13 · Ball in 3D | 🔜 planned | 9 (12 for triangulation) | flight between bounces in 3D; contact height, rising/falling, net clearance, serve speed | — |
| 14 · Body in 3D + comparison | 🔜 planned | 10, 11 (12 for triangulation) | 3D skeleton, strokes aligned in time, overlay with a reference, a 3D view without the video | — |
| 15 · Reports, progress, tips | 🔜 planned | 8, 9, 11 (14) | a session report, progress across sessions, rule-based tips, then tips phrased by an LLM | — |
| 16 · Platform | 🔜 planned | 6 | accounts, privacy, sharing, phone upload, GPU queue, hosting | #26 |
| 17 · Wrist sensor: a watch app | 💡 idea | 10 | a Wear OS app (Pixel Watch) that records the racket wrist's accelerometer and gyroscope during practice; synced to the video at each contact; strokes counted and named, wrist speed, contact to the millisecond | — |

Two things run through every phase:
- **Labels.** Today: 34 strokes from one player, no slices. A number is only trusted with about 30 labels per class across 3+ videos ([TLD-0010](tld/0010-automatic-stroke-classification.md)). From phase 6 on, labels come from real player footage, not broadcast.
- **Evaluation.** Every model is scored on videos it never saw, and every PR states its gain in numbers. From phase 6 on, the test set is the owner's own recordings.

## What each measure needs

| Measure | Setup | Phases |
|---|---|---|
| sprint / top speed, average and median speed, distance, court coverage heatmap | B | 4 ✅, 8 (median) |
| steps per point and to reach the ball | B | 8 (needs the ball's hits, 5) |
| split step: timing ✅, width | B | 8 |
| split step against the opponent's hit; reaction time | B (BB better) | 8 from the ball's hits; 7 for the opponent's body |
| when the stroke begins and ends | B | 3 ✅, 10 (better) |
| stroke class, contact moment | B | 3 ✅, 10 |
| racket drop, end of swing position, wrist angle | B (BS better) | 11 |
| racket head speed at contact | B: from the racket's known length; BS: true | 11, 14 |
| ball distance to the body at contact | BS (B rough) | 11, 14 |
| ball height at contact; rising or falling, and how much | BS (B from physics) | 13 |
| net clearance; ball too high; the ball's arc | BS (B from physics) | 13 |
| serve speed | B rough (contact to bounce); BS true | 9, 13 |
| serve %, in/out, where forehands are hit from and land | B | 9 |
| max ball speed, rally length, points won by stroke | B (BB for both players) | 9 |
| contact points in 3D for a match, each showing its pose | BS | 13, 14 |
| strokes compared with a reference player, 3D overlay | B (2D) / BS (3D) | 14 |
| movement without the video (skeleton on a plain court, 3D replay) | B | 8 (2D), 14 (3D) |
| unforced errors | B | 15+ (needs a reliable point and stroke model) |
| tips ("move towards the ball", "turn your torso sooner", "split step later") | B | 15 |

## Phases

### 1 · Body pose ✅
The near player's skeleton in every frame: YOLO26m-pose + BoT-SORT, identity stitched across tracker switches, camera cuts and cross-fades, gaps filled and smoothed, drawn over the video.

### 2 · Web app ✅
Upload, library, a frame-accurate player, keyboard-first labelling, the pipeline run from the browser, settings in `ricardovsky.toml`, and the GPU worker as a service that `make deploy` starts. The videos can live on another disk. CI runs the whole suite on every PR.

### 3 · Strokes v1 ✅
Contact = the wrist-speed peak; class from rules on the pose. On the first 2 videos: contact F1 0.83 at ±0.15 s; serve 0.97, forehand 0.91, backhand 1.00. **Optimistic:** the rules were tuned on those videos. Stroke sets keep every run and the hand labels side by side.

### 4 · Court geometry ✅
The court fitted to the lines in each camera shot gives the camera. From it: positions in metres, near and far by court half, the net in 3D, and hand corrections. Keyframes come every 0.1 s, and the court glides across a pan. Left for phase 6: the far baseline behind the net tape (#27), and a learned keypoint model for cameras the line fit can't handle (#22, #28).

### 5 · Ball + racket 2D 🔨
- **Ball:** a heatmap model (RacketVision's TrackNetV3), outliers dropped, short gaps filled, never across a cut; bounces and hits in court metres ✅.
- **Racket:** 5 keypoints per racket (YOLO26-pose fine-tuned on RacketVision tennis), the one nearest the racket-hand wrist. The weights finish training on 2026-12-19.

### 6 · Real footage 🔜 next
The product's videos are not broadcast. They come from a phone on a fence or tripod, lower and closer, 1080p, sometimes handheld.
- **The owner's recordings become the test set:** one practice and one match from behind a baseline, and later the same with a side view. They are labelled and measured, and every phase after this reports on them.
- **A capture guide** on the upload page covers where to put the phone, its height and its framing, and checks the first frames: is the court in view?
- **Pick the player** ✅ [TLD-0023](tld/0023-pick-the-player.md) (#49): a click on the near (and far) player, so a coach on the near half is never followed;
- **Capture guide** ✅ [TLD-0025](tld/0025-capture-guide.md) (#50): How to film on the home page, and a camera check on a few frames after each upload;
- **Trim dead time** ✅ [TLD-0024](tld/0024-trim-dead-time.md) (#52): the rallies from the ball's track, Skip dead time on the page (the steps still see every frame);
- **Robustness:** court-level and low cameras (lines from long blobs first, so a crowd doesn't hide the court ✅ #54), a pretrained court-keypoint model where the line fit fails (#22, #28), the far baseline behind the net (#27), and a shaky handheld camera (stabilise on the court lines).
- **Trim dead time:** cut out the time between points and while picking up balls, for the player's viewing and for the GPU's time.

Exit: court, pose and ball found on most frames of the owner's own videos, with numbers per video.

### 7 · Both players 🔜 next
Today the pose step follows the near player only, and deliberately ignores the far half ([TLD-0019](tld/0019-near-player-by-court.md)). Opponent metrics and match stats need both.
- the far player's skeleton as a second track, picked by the same court-half rule, `[pose] players` to track one or both, the page's Players select to show near, far or both ✅ [TLD-0022](tld/0022-both-players.md);
- one identity per person for the whole video, across changeovers (#43), from appearance (clothes colour) and the court half ✅ [TLD-0035](tld/0035-one-person-across-changeovers.md) step 1 (tested on a simulated changeover; a match video still to come);
- the player names the two people once ("me", "opponent") and the stats use those names.

Exit: both players tracked on the owner's match video, with identity kept across every changeover.

### 8 · Movement v2 🔜 next
It finishes the footwork list in 2D, from data that exists:
- split-step width (the feet apart at landing), reaction time (from the opponent's hit to the first move), split-step timing against the opponent's hit;
- steps from the opponent's hit to the contact, per stroke and averaged; median and average speed;
- **a view without the video:** the skeleton over a plain court drawing, and the court map replaying the movement.

### 9 · Rallies + match stats 🔜
Points from the ball's events: a serve starts a point; it ends when the ball bounces twice, goes out or goes into the net.
- per point: who served, rally length, how it ended, who won it (the player confirms or fixes it, like strokes);
- **match stats:** first and second serve %, aces and double faults, serve placement, rough serve and ball speed (2D, from contact to bounce), where each stroke is hit from and lands, court coverage per player, rally-length distribution, points won by stroke and by rally length;
- a score sheet the player can correct, which also fixes the point boundaries.

### 10 · Strokes v2: fusion 🔜
Pose, ball and racket together (TLD-0016 draft, #40): contact is where the ball turns near the racket head, interpolated between frames. The class comes from the racket's and the ball's side and the swing path, with a learned model kept only if it beats the rules on held-out videos. Every correction the player makes is recorded and used to re-fit and retrain (#19).

### 11 · Swing metrics 2D 🔜
Designed as motion, not frames: the racket tracked as a body held in the hand ([TLD-0028](tld/0028-racket-tracking.md)), and the player as a chain of segments whose angles, angular velocities and sequencing define each stroke's phases and measures ([TLD-0029](tld/0029-motion-model.md)).
From the racket keypoints over each stroke: racket drop below the ball before the swing, the swing path (low to high), position at the end of the swing, wrist angle (forearm against the racket shaft), and contact distance to the body (rough in 2D). Racket head speed in m/s uses the racket's known length (about 0.69 m) as the scale, so it needs no 3D.

### 12 · Sessions: several videos of one scene 🔜
A session groups videos filmed at the same time from different places, typically each baseline (BB) or back plus side (BS).
- **sync** by cross-correlating the hit sounds (a clap at the start as the fallback), shown so the player can nudge it;
- one court frame, each video with its own court and camera; the session's tracks fused per player and per measure (the best view for each);
- the page plays the videos side by side, in sync.

It needs a schema change (a sessions table, each video's time offset), so a full TLD.

### 13 · Ball in 3D 🔜
- **one camera:** fit a ballistic arc with drag between each hit and bounce, through the 2D track and the bounce points in metres. That gives the ball's height at contact, rising or falling, net clearance and serve speed. It is a guess where the arc is short.
- **two cameras (12):** the ball triangulated in each frame, which also checks the one-camera fit.

### 14 · Body in 3D + comparison 🔜
- the body in 3D: a 2D-to-3D lifting model on one camera, triangulated with two;
- strokes aligned in time (contact as time 0, then dynamic time warping), and compared on joint angles, racket drop, contact point and rotation timing;
- **a reference library:** the player's own best strokes, a coach's, or licensed pro strokes, overlaid as a "ghost" in 3D or on the video;
- a 3D replay without the video: the court, both players, the ball, from any angle.

### 15 · Reports, progress, tips 🔜
- a session report: the key numbers, three things that went well and three to work on, each with clips;
- progress across sessions, such as split-step timing, first-serve %, contact height and depth, and speed in the last set against the first;
- tips: rules first ("your split step lands 0.2 s after the opponent's contact on 70 % of returns"), then an LLM that phrases them as a coach would, from the measured numbers only.

### 16 · Platform 🔜
Accounts, private by default; sharing a session or a clip with a coach; upload from a phone (resumable); a GPU queue with several workers (#26); hosting; data deletion. Footage of minors needs special care.

### 17 · Wrist sensor: a watch app 💡
A Pixel Watch on the racket wrist measures what the video is weakest at: the wrist's rotation speed and the instant of contact. No camera angle, blur or slow motion affects it.
- **The app:** Wear OS, recording the accelerometer and gyroscope during a session. Health Connect has no raw motion data, so it reads the sensors itself. The session goes to the phone, then is uploaded next to the video.
- **Sync with the video:** a contact is a sharp spike in acceleration. Matched to the strokes found in the video (10), the spikes align the two clocks to within a frame. After that, every stroke gets its exact contact time from the watch.
- **What it adds:**
  - strokes counted and named with no video at all. Wrist motion data is a well-studied way to classify tennis strokes, and our video labels can train it;
  - the wrist's angular speed, the input the motion model (11) can't see in 2D;
  - live counts on the watch during practice.
- **Limits:**
  - it measures the wrist, not the racket head: head speed still needs the racket's length and its angle to the forearm;
  - one player only, the one wearing the watch;
  - sample rate and battery life on the watch decide how fine and how long a session can be, and are to be measured on the device.

## Tools track: helping hands for development
Alongside the phases, tools that make the next phase cheaper to build. Most of them feed the model loop in [mlops.md](mlops.md): label, export, train, evaluate, promote.

| Tool | Status | Feeds | Tickets |
|---|---|---|---|
| Training data page: frames labelled for a model, the racket first (box + 5 points, the current model's guess to correct) | ✅ done | 10, and every trained model | [TLD-0026](tld/0026-training-data-page.md) |
| Our racket labels into training: export split by video, both test sets, promotion | ✅ done (a real run waits for labels) | 10, 11 | [TLD-0027](tld/0027-own-racket-dataset.md) |
| Next labelling tasks on the same page: the ball (a point), the court's 14 keypoints (#22), stroke contact frames | 💡 idea | 5, 6, 10 | — |

## Ideas, not scheduled yet

What players and coaches would likely pay for, beyond the list above:
- **Auto-edit:** the match cut down to its points only, with a highlight reel of the longest rallies and best winners, ready to share.
- **Line calls on demand:** "was that out?" from the bounce in metres, with a replay of the bounce.
- **Drill mode** for practice with a coach or a ball machine: counts per stroke, consistency, depth and target zones ("70 % past the service line"), as a score.
- **Serve lab:** toss height and how consistent it is, trophy position, rhythm, placement chart, speed trend.
- **Fatigue:** speed, reaction time and depth over a long match.
- **Coach tools:** notes and drawings on a frame, voice notes, a student list, side-by-side review.
- **Club courts:** a fixed camera per court that records every booking (a club partnership).
- **Leaderboards and challenges** within a club: fastest serve, longest rally, best split-step timing.
- **Doubles**, later: four players and the team's positions.
- **Padel and pickleball:** the same pipeline with another court model. Both are fast-growing markets.
- **Wearables:** heart rate from a watch on the same timeline as the points.

## Earlier roadmaps

| 2026-12-18 | Now |
|---|---|
| 1–3 Body pose, Web app, Strokes v1 | 1–3, unchanged |
| 4 Court geometry | 4, done |
| 5 Ball + racket 2D | 5 |
| 6 Fusion: strokes v2 | 10, after real footage (6), both players (7), movement v2 (8) and match stats (9) |
| 7 3D | split into 12 (several videos), 13 (ball) and 14 (body and comparison) |
| 8 Biomechanics | split into 8 (movement), 11 (swing in 2D), 14 (3D comparison) and 15 (reports and tips) |
| — | new: 6 Real footage, 7 Both players, 9 Rallies + match stats, 12 Sessions, 15 Reports, 16 Platform |

The first roadmap (body stick figure, feet keypoints, racket, web app, evaluation, world/3D) was reordered on 2026-12-18 after strokes v1 showed what limits the classification.
