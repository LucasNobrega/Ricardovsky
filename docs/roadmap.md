# Roadmap

**Next outcome — a club player can find and review their own forehands from one phone recording without help.** We should prove that experience before expanding into coaching, match adjudication or 3D reconstruction.

[Recent deliveries](#recent-deliveries) · [Delivery plan](#delivery-plan) · [Data science](#data-science-opportunities) · [Release criteria](#release-criteria) · [Technical progress](#progress) · [Long-term phases](#phases)

## Detection priorities

| Priority | Work | Completion check | Status |
|---|---|---|---|
| P0 | Expose raw detection results and disable motion corrections for a baseline | Inspect per-frame pose, ball and racket measurements with gaps preserved. Keep motion processing available for comparison. | Implemented |
| P0 | Remove forced wrist attachment | The baseline keeps the measured handle in storage and playback. The original motion strategy remains available for comparison. | Implemented |
| P0 | Add racket geometric validation | Flag implausible shaft and head geometry without rewriting evidence. | Implemented |
| P1 | Establish a labelled detection benchmark | Score pose, ball and racket accuracy and missed detections on held-out clips by view and occlusion. | Planned |
| P1 | Introduce hand and grip detection | Locate the dominant grip separately from the wrist and physical handle end. | Implemented · optional MediaPipe model, coverage evaluation ongoing |
| P1 | Implement player-relative stroke classification | Use body orientation and handedness across front, rear and side views. | Implemented · rules and fusion, independent validation pending |
| P1 | Train semantic court detection | Identify visible lines or keypoints in partial, handheld and side views and evaluate calibration separately. | Planned |
| P2 | Evaluate motion models against the detection baseline | Compare identical frames with each correction enabled separately. Measure displacement, false positives, coverage and stroke accuracy. | Planned |

### Exploratory check on 22 December 2026

On 27 videos with 2,090 manual strokes, the rules matched 1,114 events with both classifiers. Player-relative classification increased correct types from 647 to 703 and joint F1 from 0.339 to 0.368. This replay used existing pose and object files without hand landmarks. Only 33 strokes had exact contact times. The other 2,057 used live intervals. These measurements have no independent holdout.

On the existing pose and racket tracks, the optional hand detector located the right hand in 983 of 2,169 Murray frames and 3 of 66 Djokovic frames. The shaft check accepted 567 and 2 right-hand contacts respectively. These counts measure coverage. A labelled grip benchmark is still needed for accuracy.

## Current assessment

21 December 2026 · Reviewed through [PR #109](https://github.com/LucasNobrega/Ricardovsky/pull/109) against the [engineering review](evaluation-2026-12-20.md), [ML review](ml-review-2026-12-21.md) and [model results](results.md). The delivery dates are proposals. A completed phase means its core workflow is available. Independent validation has its own milestones.

| Area | What works today | What limits the next release |
|---|---|---|
| Player experience | Upload, camera check, player selection, stroke counts, filters and replay in video order | Test whether a new player can reach the first useful replay unaided and recover from a failed job or empty result. |
| Vision | Court fitting, both player tracks, identity selection, ball tracking, racket detection with geometry checks and 2D motion | Check side views, changeovers and swing occlusions on independent recordings. Projected positions can still be wrong. |
| Evidence | Rules, fusion, temporal and hybrid baselines with per-video comparisons | Broadcast results cover few players. [Reviewed scoring and grouped partitions](tld/0037-evaluation-integrity.md) need new independent phone footage. |
| Operations | Persistent jobs, timing, cancellation, recovery, CI and isolated training runs with explicit promotion | Rehearse promotion and rollback on real inputs. Measure capacity and test access controls before a remote pilot. |
| Presentation | Source, design records and a worked model comparison | A visitor still needs a cleared, playable example to judge results without a GPU. |

## Recent deliveries

Merged since the [pilot plan](https://github.com/LucasNobrega/Ricardovsky/pull/83). The last column identifies the next check or decision for each area.

| Area | Available on main | Remaining work |
|---|---|---|
| Player identity and movement · 7–8 | Select “The player is” in Details, see names on both skeletons and keep the selected player's strokes. Split-step width uses metres on a calibrated court or hip widths otherwise. [PR #85](https://github.com/LucasNobrega/Ricardovsky/pull/85), [PR #88](https://github.com/LucasNobrega/Ricardovsky/pull/88) | Verify identity through real changeovers ([#43](https://github.com/LucasNobrega/Ricardovsky/issues/43)). Measure reaction time and steps to contact separately. |
| Review and playback · 2, 6 | Inspect runtime and throughput by pipeline step. Filter strokes by type, see counts and step through matching replays in recording order. [PR #91](https://github.com/LucasNobrega/Ricardovsky/pull/91), [PR #92](https://github.com/LucasNobrega/Ricardovsky/pull/92), [PR #93](https://github.com/LucasNobrega/Ricardovsky/pull/93), [PR #94](https://github.com/LucasNobrega/Ricardovsky/pull/94) | Time the path from upload to first replay on a long phone recording ([#51](https://github.com/LucasNobrega/Ricardovsky/issues/51)). |
| Labelling · 2, 5, 10 | Customise stroke shortcuts. Jump to a frame on the racket timeline, check labels, skips and drafts, keep zoom across frames and move the racket or individual points. Middle-click marks a hidden point. [PR #95](https://github.com/LucasNobrega/Ricardovsky/pull/95), [PR #99](https://github.com/LucasNobrega/Ricardovsky/pull/99), [PR #108](https://github.com/LucasNobrega/Ricardovsky/pull/108), [PR #109](https://github.com/LucasNobrega/Ricardovsky/pull/109) | Check corrections per minute and how often a carried label needs repositioning during fast swings. |
| Training and evaluation | Isolate experiments, compare runs, promote and roll back checkpoints. Freeze grouped splits, mark reviewed ranges and reserve final tests. [PR #86](https://github.com/LucasNobrega/Ricardovsky/pull/86), [PR #87](https://github.com/LucasNobrega/Ricardovsky/pull/87), [PR #89](https://github.com/LucasNobrega/Ricardovsky/pull/89) | Rehearse recovery on real data and freeze a new independent phone test set ([#53](https://github.com/LucasNobrega/Ricardovsky/issues/53)). |
| Analytics and corrections | Inspect class balance, split warnings, review gaps, correction history and errors by recording. Prioritise uncertain racket frames for training. [PR #90](https://github.com/LucasNobrega/Ricardovsky/pull/90), [PR #101](https://github.com/LucasNobrega/Ricardovsky/pull/101), [PR #102](https://github.com/LucasNobrega/Ricardovsky/pull/102) | Compare labelled data gained per hour against random sampling. Automatic retraining remains open ([#19](https://github.com/LucasNobrega/Ricardovsky/issues/19)). |
| Racket training · 5 | Pass training arguments, record settings and [compare runs](results.md). Kaggle run 1 was promoted. Run 2 used the previous dataset and stayed below the promotion threshold. [PR #96](https://github.com/LucasNobrega/Ricardovsky/pull/96), [PR #97](https://github.com/LucasNobrega/Ricardovsky/pull/97), [PR #98](https://github.com/LucasNobrega/Ricardovsky/pull/98), [PR #100](https://github.com/LucasNobrega/Ricardovsky/pull/100), [PR #103](https://github.com/LucasNobrega/Ricardovsky/pull/103), [PR #104](https://github.com/LucasNobrega/Ricardovsky/pull/104) | Verify the mounted dataset version and frame counts before training on the larger export. |
| Stroke models · 10 | Tested timing cues and added optional contact, supervision, calibration and network experiments. [PR #84](https://github.com/LucasNobrega/Ricardovsky/pull/84), [PR #105](https://github.com/LucasNobrega/Ricardovsky/pull/105) | Compare candidates on identical reviewed phone sessions. Fusion remains the default. |
| Vision experiments · 1, 5 | Wrist-guided crops, adaptive pose smoothing and Kalman ball association, including the court-calibrated 3D filter, can be selected in settings. [PR #106](https://github.com/LucasNobrega/Ricardovsky/pull/106), [PR #107](https://github.com/LucasNobrega/Ricardovsky/pull/107) | Run the [paired comparisons](#vision-algorithm-backlog). The 3D filter helps choose ball detections. Phase 13 flight measurements remain open. |
| Camera views and swing tracking · 1, 4–6 | Angled court fits, stronger manual player picks across fades, wrist-based selection and visibly marked racket projections. [PR #108](https://github.com/LucasNobrega/Ricardovsky/pull/108), [PR #109](https://github.com/LucasNobrega/Ricardovsky/pull/109) | [Paired replays](results.md#offline-racket-reconstruction) compare two offline fits. Validate on independent phone sessions before changing the default. An optional hand model detects grip contacts ([#110](https://github.com/LucasNobrega/Ricardovsky/issues/110)). |

### Player tracking follow-up

Automatic tracking now chooses the largest detected person by bounding-box area at each pose sample, separately for each court half when calibrated. A manual pick takes priority. If a spectator moves closer to the camera, size alone can still select the wrong person.

- [Wrong-person tracking #111](https://github.com/LucasNobrega/Ricardovsky/issues/111) tracks the remaining failures. Check the opening shot, changes of view and recovery after an occlusion. Count frames assigned to the wrong person.
- [Player selection #112](https://github.com/LucasNobrega/Ricardovsky/issues/112) covers a clearer selection and lock workflow. The current controls let the user pick a near or far player on a frame and rerun Body pose.

## Delivery plan

Proposed eight-week cycle, 4 January–28 February 2027. Assume one part-time developer. Each week has one primary deliverable. Begin recruiting volunteers in week 1 and collect footage throughout. If permission or labels arrive late, keep the demo local, report the shortfall and move the pilot date. Keep the evaluation criteria fixed.

| Week | Lead responsibility | Deliverable and acceptance check |
|---|---|---|
| 1 · 4–10 Jan | Engineering | **Protect experiments.** [Implementation and synthetic checks](tld/0036-experiment-management.md) are in place. Rehearse on a disposable copy of real inputs. Verify the active checksum survives a holdout run and a promote/rollback cycle. |
| 2 · 11–17 Jan | Data science | **Freeze the evaluation protocol.** [Grouping and coverage checks](guide.md#freeze-a-dataset) are implemented. Record the real sessions, sources, players and reviewed windows. Inspect split counts, verify identity assignments and freeze before tuning. |
| 3 · 18–24 Jan | Product | **Show one rally.** Record a short walkthrough on cleared footage with original frames, overlays, one missed detection and its correction. Test a precomputed read-only replay without a GPU, write access or a live worker. |
| 4 · 25–31 Jan | Vision | **Baseline on phones.** Target five players with two sessions each for the first diagnostic sample. Compare fusion and hybrid on the same covered intervals. Publish failures, support counts, timing, memory and cost per video minute. Keep final test players sealed. |
| 5 · 1–7 Feb | Engineering | **Fix the biggest observed error.** Choose one cause by frequency and player impact, such as wrong identity or late contact. Add a regression clip or synthetic fixture, rerun validation and document gains and regressions. |
| 6 · 8–14 Feb | Product | **Make review self-service.** Guide upload, camera check, player selection and analysis. Use the existing counts and replay filters to find a forehand. Test an empty result, a failed job, a correction and a return visit in the browser. |
| 7 · 15–21 Feb | Operations | **Rehearse a private pilot.** Run the access, deletion, recovery and capacity checks below. Use supervised local sessions if remote access is unready. |
| 8 · 22–28 Feb | Product | **Observe five first-time players.** Record unassisted completions, time to first useful replay, corrections and failure reasons. Publish a decision to expand, repeat or narrow the pilot. |

At each weekly review, attach a demo, test result or benchmark to the relevant [issue](https://github.com/LucasNobrega/Ricardovsky/issues). Record the remaining risk and choose one next action. If capacity falls short, defer new metrics and visual polish first. Keep data integrity, permissions and access controls in scope.

## Data science opportunities

[Analytics](guide.md#analytics) now shows class balance, recording diversity, review gaps and comparable experiment results. Use it to prioritise new training footage. [Annotation tools](guide.md#choosing-what-to-label) now support player orientation, recording context, training-frame recommendations, correction history and racket validation breakdowns. Compare active and random labelling at equal time on independent recordings. The next evidence milestone is a benchmark on independently recorded phone sessions.

**First establish the ground truth.** Inventory videos, source matches, players, sessions, cameras, frame rates, handedness, class counts and fully labelled time ranges. Record permission for analysis, training and public display separately. Use pseudonymous IDs and keep raw footage private by default. Have a second reviewer label a sample independently. Report type agreement and median contact disagreement in frames and milliseconds before choosing a timing tolerance.

| Question | Experiment | Decision it informs |
|---|---|---|
| Does the hybrid help club players? | Compare rules, fusion, learned and hybrid per session. Report detection precision/recall, matched-type macro-F1, confusion matrices and joint time-and-type F1. | Change the default only if joint F1 improves on validation without a meaningful recall loss. Define the acceptable loss before running. |
| Do timing cues help? | Train with and without fusion contact peaks, ball turns and wrist speed on identical splits and seeds. Compare timing errors, detection F1 and runtime, including clips with missing ball tracks. | Retain the extra inputs only if improvements repeat across players. |
| Which recordings fail? | Break down misses and false positives by camera height, angle, device, lighting, surface, FPS, level and handedness. Compare broadcast and phone footage separately. | Improve capture guidance or target new data before changing the model. |
| Where does error enter the pipeline? | Replace one predicted input at a time with reviewed court, pose, ball or racket labels. Compare downstream contact error and stroke F1 on identical clips. | Prioritise the component whose correction recovers the most missed or mistimed strokes. |
| Which labels are worth collecting? | Compare uncertainty sampling, fusion/network disagreement and random selection at equal annotation time. Keep evaluation clips out of the pool. | Adopt active learning only if validation gains per annotator hour improve over random sampling. |
| When should a measurement be hidden? | Separate observed, interpolated and corrected points. Compare confidence bands to actual errors and plot error against retained coverage. Check 2D speed against synchronised reference footage. | Decide when to show a value, warn or withhold it. Defer absolute speed claims without reference data. |
| Is the session useful? | Track time from upload and separately from analysis completion to first replay, edits per ten predictions and voluntary repeat use with consent. | Distinguish slow inference from confusing navigation. Prioritise the larger source of abandonment. |

**Scoring rules.** Use separate training, validation and final test groups. Any racket dataset repeatedly used for promotion belongs in validation. Freeze a fresh test set before model selection. Score predictions only inside reviewed ranges. Match once per event, separate exact contacts (report ±150 ms and frame error) from live intervals, and include fully reviewed negative footage. Report denominators, per-player results and paired differences. With sufficient independent players, bootstrap by player for uncertainty intervals. Avoid treating neighbouring frames as independent samples.

**Collection after the pilot.** Aim for 20–30 players, 50–100 sessions, 3,000–5,000 strokes, at least five courts and three devices. Seek underrepresented classes, left-handers, varied skill levels, indoor and outdoor light, and 25–60 FPS. These are recruitment targets. Use learning curves and uncertainty to decide whether more data is needed.

**Component benchmarks.** Track court reprojection error, player identity switches per changeover, pose and racket keypoint accuracy, ball recall and localisation, bounce timing and position, and movement distance error. For training decisions, pair each component score with the effect on the player-facing result.

## Release criteria

| Decision | Evidence required |
|---|---|
| Publish a portfolio demo | Document rights for example footage, weights and assets. Use a read-only export with no private metadata, upload route or job controls. Verify playback in a fresh browser. |
| Invite remote testers | Authenticate users and enforce ownership on video, derived files, labels and jobs. Demonstrate that a second account cannot read, change or cancel another user's work. Test HTTPS, quotas, retention, deletion, restore, worker failure alerts and interrupted-job recovery. |
| Expand the pilot | Proposed target of at least four of five players finding and replaying their own forehand unaided within two minutes of analysis finishing. Record processing wait separately. Investigate every wrong-player result. Five users provide usability feedback only. |
| Open public uploads | Require a separate release review of privacy, software and model licences, abuse controls, support capacity and cost. Measure queue delay, throughput, peak RAM/VRAM, disk growth and failure rate on target hardware before setting limits. |

**Engineering follow-up.** Pin reproducible CPU and GPU environments and test a clean installation. Run the existing browser checks in CI and extend them to the full review flow. Extract training and promotion from the worker CLI as their tests are added. Replace global application lookups where they impede experiment isolation. Keep the single-worker SQLite design until measurements justify a change.

**Deferred beyond this cycle.** Full match scoring, new footwork metrics, multi-camera reconstruction, wearables, automated coaching and academy accounts. A basic replay list can ship independently of full phase 15 reports. Revisit the order after the pilot.

## Long-term vision

A player records practice on one or more phones, reviews movement and technique, corrects detections and compares sessions over time. Future coaching suggestions depend on validated measurements and evidence that the advice helps.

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
    P5["5 · Ball + racket 2D"]:::done
  end
  subgraph core["Product core: 2D, one camera"]
    P6["6 · Real footage"]:::now
    P7["7 · Both players"]:::now
    P8["8 · Movement v2"]:::now
    P9["9 · Rallies + match stats"]:::later
    P10["10 · Strokes v2: fusion"]:::now
    P11["11 · Swing metrics 2D"]:::done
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
  classDef later fill:#2b313c,stroke:#6e7787,color:#e8ebf0
```

Green indicates implemented features, amber indicates partially delivered phases and grey indicates future scope. Implementation status does not establish measurement accuracy. See the [delivery plan](#delivery-plan) for scheduling.

## Progress

| Phase | Status | Needs | Shipped / planned | Tickets |
|---|---|---|---|---|
| 1 · Body pose | ✅ done | — | YOLO pose + BoT-SORT, near-player stitching across cuts, smoothing, skeleton overlay | [TLD-0006](tld/0006-body-skeleton-overlay.md), #1, #8, #11 |
| 2 · Web app | ✅ done | — | CI/CD, SQLite, library, player, labelling, upload, pipeline jobs, settings, worker service, videos on their own disk | TLD-[0001](tld/0001-ci-cd.md)–[0005](tld/0005-home-and-labelling-pages.md), [0007](tld/0007-video-pipeline-runs.md)–[0009](tld/0009-architecture-and-code-structure.md), [0013](tld/0013-managed-worker.md), [0015](tld/0015-object-oriented-structure.md), [0020](tld/0020-videos-folder.md) |
| 3 · Strokes v1 | ✅ done | 1 | contact at wrist-speed peaks, class by rules, `make eval-strokes`, stroke sets | [TLD-0010](tld/0010-automatic-stroke-classification.md), [TLD-0012](tld/0012-stroke-sets.md) |
| 4 · Court geometry | ✅ done | 1 | court per shot, camera, metres, near/far by court half, corrections, the court following the camera | [TLD-0014](tld/0014-court-geometry.md), [0017](tld/0017-player-on-court.md), [0019](tld/0019-near-player-by-court.md), [0021](tld/0021-court-follows-the-camera.md); left: [#27](https://github.com/LucasNobrega/Ricardovsky/issues/27), [#22](https://github.com/LucasNobrega/Ricardovsky/issues/22), [#28](https://github.com/LucasNobrega/Ricardovsky/issues/28) |
| 5 · Ball + racket 2D | ✅ done | 4 | Ball tracks, bounce locations, five racket keypoints and optional tracking through gaps. Independent phone evaluation remains open. | [TLD-0011](tld/0011-ball-and-racket-tracking.md), [TLD-0028](tld/0028-racket-tracking.md), [#53](https://github.com/LucasNobrega/Ricardovsky/issues/53), [#110](https://github.com/LucasNobrega/Ricardovsky/issues/110) |
| 6 · Real footage | 🔨 in progress | 4 | Capture guide, camera check, player picks and dead-time skipping shipped. Benchmark long clips, handheld cameras and real side views. | [TLD-0023](tld/0023-pick-the-player.md), [TLD-0024](tld/0024-trim-dead-time.md), [TLD-0025](tld/0025-capture-guide.md), [#51](https://github.com/LucasNobrega/Ricardovsky/issues/51), [#53](https://github.com/LucasNobrega/Ricardovsky/issues/53) |
| 7 · Both players | 🔨 in progress | 1, 4 | Both tracks, appearance grouping, identity selection and stroke attribution shipped. Real-match changeover validation remains. | [TLD-0035](tld/0035-one-person-across-changeovers.md), [#43](https://github.com/LucasNobrega/Ricardovsky/issues/43) |
| 8 · Movement v2 | 🔨 in progress | 4, 5 | Split-step timing and width shipped. Steps to contact, reaction time, median speed and standalone replay remain. | [PR #88](https://github.com/LucasNobrega/Ricardovsky/pull/88) |
| 9 · Rallies + match stats | 🔜 planned | 3, 5, 7 | rallies and points from the ball's hits and bounces; serve %, in/out, placement, speeds, coverage | — |
| 10 · Strokes v2: fusion | 🔨 in progress | 5, 6, labels | Live labels, fusion, learned and hybrid spotters shipped. Compare optional models on independent sessions before changing defaults. | [Experiments](stroke-experiments.md), [results](results.md#strokes), [#19](https://github.com/LucasNobrega/Ricardovsky/issues/19) |
| 11 · Swing metrics 2D | ✅ done | 5, 10 | the motion model: the chain's angles and angular speeds, phases, sequencing, racket drop, finish, head speed (in the picture), lag, contact relative to the body | [TLD-0029](tld/0029-motion-model.md) |
| 12 · Sessions: several videos | 🔜 planned | 4 | videos of one scene grouped, synced by sound, one court frame, fused tracks | — |
| 13 · Ball in 3D | 🔜 planned | 9 (12 for triangulation) | flight between bounces in 3D; contact height, rising/falling, net clearance, serve speed | — |
| 14 · Body in 3D + comparison | 🔜 planned | 10, 11 (12 for triangulation) | 3D skeleton, strokes aligned in time, overlay with a reference, a 3D view without the video | — |
| 15 · Reports, progress, tips | 🔜 planned | 8, 9, 11 (14) | a session report, progress across sessions, rule-based tips, then tips phrased by an LLM | — |
| 16 · Platform | 🔜 planned | 6 | accounts, privacy, sharing, phone upload, GPU queue, hosting | [#26](https://github.com/LucasNobrega/Ricardovsky/issues/26) |
| 17 · Wrist sensor: a watch app | 💡 idea | 10 | a Wear OS app (Pixel Watch) that records the racket wrist's accelerometer and gyroscope during practice; synced to the video at each contact; strokes counted and named, wrist speed, contact to the millisecond | — |

Use the [evaluation protocol](#data-science-opportunities) for all phases. Historical counts in design records describe individual experiments.

## What each measure needs

| Measure | Setup | Phases |
|---|---|---|
| sprint / top speed, average and median speed, distance, court coverage heatmap | B | 4 ✅, 8 (median) |
| steps per point and to reach the ball | B | 8 (needs the ball's hits, 5) |
| split step: timing ✅, width ✅ (metres with a court, hip widths without) | B | 8 |
| split step against the opponent's hit; reaction time | B (BB better) | 8 from the ball's hits; 7 for the opponent's body |
| when the stroke begins and ends | B | 3 ✅, 10 (better) |
| stroke class, contact moment | B | 3 ✅, 10 |
| racket drop, finish position, racket lag relative to the forearm | B (BS better) | 11 |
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

## Vision algorithm backlog

The [algorithm inventory](algorithms/README.md) lists the current defaults and alternatives. The [motion reconstruction proposal](algorithms/motion-reconstruction.md) connects phases 1, 5, 10 and 11. Its first experiment fits the shoulder, elbow, wrist and racket together, keeping the wrist as the pivot. Compare it with the held tracker using the [masked swing benchmark](algorithms/reconstruction-benchmark.md) before adding hand landmarks or learned stroke patterns.

Keep current defaults until paired validation on the same reviewed phone recordings. Candidates 2, 1 and 3 are implemented and awaiting comparison. Track runtime per video minute alongside accuracy. Reserve the final test for the selected configuration.

| ID | Algorithm | Status | Acceptance evidence |
|---|---|---|---|
| 2 | Racket detection v2 | Opt-in · validate | Compare wrist-guided player crops and adaptive resolution with full-frame YOLO. Report near-player recall, PCK, false positives on empty frames and latency by racket size. |
| 1 | Ball tracking v2 | Opt-in · validate | Compare the court-calibrated 3D EKF with 2D Kalman and nearest association across static and moving cameras. Test ballistic gap reconstruction separately against quadratic tracking. Measure occlusion error, wrong associations and hit/bounce recall around turns. |
| 3 | Pose refinement | Opt-in · validate | Compare adaptive smoothing and projected limb constraints with Savitzky–Golay. Measure joint jitter, wrist peak timing, bone-length outliers and downstream stroke F1. |
| 4 | Player tracking v2 | Planned · phase 7 | Combine appearance embeddings, motion prediction and re-identification. Count ID switches and recoveries after occlusions and changeovers. |
| 5 | Court detection v2 | Planned · phase 6 | Refine homographies over time with camera motion compensation and geometric consistency checks. Measure line reprojection error and drift during pans. |
| 6 | Rally segmentation | Planned · phase 9 | Separate preparation, active play, interruptions and point endings. Score boundaries and missed rallies against reviewed points. |
| 8 | Joint arm and racket reconstruction | P0 · [#114](https://github.com/LucasNobrega/Ricardovsky/issues/114) · [tickets](algorithms/motion-reconstruction.md#implementation-tickets) | Compare head position and shaft angle through gaps of 3, 5, 10 and 15 frames. Check clean frames, false positives and player switches. |
| 7 | Hand model and grip attachment | Detection available, attachment deferred · [#110](https://github.com/LucasNobrega/Ricardovsky/issues/110) | Compare a knuckle-based grip with the dominant wrist on forehands and two-handed backhands. Check hand swaps, missed frames and handle error against manual labels. Keep the wrist anchor in production. |

## Phases

### 1 · Body pose ✅
The near player's skeleton across frames: YOLO26m-pose + BoT-SORT, identity stitched across tracker switches, camera cuts and cross-fades, gaps filled and smoothed, drawn over the video.

Manual picks take priority during stitching. Size checks reduce jumps to spectators across transitions. The Murray forehand regression covered all four main shots after the change ([PR #109](https://github.com/LucasNobrega/Ricardovsky/pull/109)).

### 2 · Web app ✅
Upload, library, a frame-accurate player, keyboard-first labelling, the pipeline run from the browser, settings in `ricardovsky.toml`, and the GPU worker as a service that `make deploy` starts. The videos can live on another disk. CI runs the whole suite on every PR.

### 3 · Strokes v1 ✅
Contact = the wrist-speed peak; class from rules on the pose. On the first 2 videos: contact F1 0.83 at ±0.15 s; serve 0.97, forehand 0.91, backhand 1.00. **Optimistic:** the rules were tuned on those videos. Stroke sets keep every run and the hand labels side by side.

### 4 · Court geometry ✅
The court fitted to the lines in each camera shot gives the camera. From it: positions in metres, near and far by court half, the net in 3D, and hand corrections. Keyframes come every 0.1 s, and the court glides across a pan. Left for phase 6: the far baseline behind the net tape ([#27](https://github.com/LucasNobrega/Ricardovsky/issues/27)), and a learned keypoint model for cameras the line fit can't handle ([#22](https://github.com/LucasNobrega/Ricardovsky/issues/22), [#28](https://github.com/LucasNobrega/Ricardovsky/issues/28)).

Side, diagonal, overhead and off-centre synthetic views passed a three-pixel keypoint tolerance ([PR #108](https://github.com/LucasNobrega/Ricardovsky/pull/108)). Test real footage at each angle, including partial courts, before claiming general camera support.

### 5 · Ball + racket 2D ✅
- **Ball:** a heatmap model (RacketVision's TrackNetV3), outliers dropped, short gaps filled, never across a cut; bounces and hits in court metres ✅.
- **Racket:** 5 keypoints per racket (YOLO26-pose fine-tuned on RacketVision tennis), the one nearest the racket-hand wrist. The overlay requires trained weights. See [racket tracking](tld/0028-racket-tracking.md) and the [results](results.md).

**Detection and display coverage measure different things.** Kaggle run 1 scored 0.682 PCK@0.1 on the RacketVision test. The selector found a racket in 66% of sampled wrist-visible frames across 17 clips before gap filling. Some clips overlap training. See the [coverage protocol](results.md#near-racket-coverage-on-our-clips-2026-12-21).

The tracker attaches the racket to the dominant wrist and retains the physical handle estimate for labelling. Short fills are dashed. Longer projections follow arm motion, appear dotted with an estimate badge and are excluded from training suggestions and swing measurements. On the Murray clip the overlay covered 1,784 of 1,788 main-scene frames, including 588 longer estimates. Four frames at a transition remained blank ([PR #109](https://github.com/LucasNobrega/Ricardovsky/pull/109)). Use the [labelled Djokovic backhand](algorithms/reconstruction-benchmark.md) for development and independent recordings for final scoring. Hand landmarks remain deferred ([#110](https://github.com/LucasNobrega/Ricardovsky/issues/110)).

### 6 · Real footage 🔨 in progress
The target recording comes from a phone on a fence or tripod, often lower and closer to the court than a broadcast camera.
- **Phone recordings.** Start with practice and match footage from behind the baseline. Reserve separate players for final testing.

- **Pick the player** ✅ [TLD-0023](tld/0023-pick-the-player.md) (#49): a click on the near or far player overrides automatic size selection for that track. See the [remaining tracking work](#player-tracking-follow-up).
- **Capture guide** ✅ [TLD-0025](tld/0025-capture-guide.md) (#50): How to film on the home page, and a camera check on a few frames after each upload;
- **Trim dead time** ✅ [TLD-0024](tld/0024-trim-dead-time.md) (#52): the rallies from the ball's track, Skip dead time on the page (the steps still see every frame);
- **Robustness:** court-level and low cameras (lines from long blobs first, so a crowd doesn't hide the court ✅ #54), a pretrained court-keypoint model where the line fit fails ([#22](https://github.com/LucasNobrega/Ricardovsky/issues/22), [#28](https://github.com/LucasNobrega/Ricardovsky/issues/28)), the far baseline behind the net ([#27](https://github.com/LucasNobrega/Ricardovsky/issues/27)), and a shaky handheld camera (stabilise on the court lines).
- **Future compute saving:** evaluate skipping inactive frames during inference separately from playback.

Exit: court, pose and ball found on most frames of the owner's own videos, with numbers per video.

### 7 · Both players 🔨 in progress
Both court halves support [automatic tracking and manual picks](#player-tracking-follow-up). Appearance grouping and player-specific stroke attribution are available for review.

- the far player's skeleton as a second track, picked by the same court-half rule, `[pose] players` to track one or both, the page's Players select to show near, far or both ✅ [TLD-0022](tld/0022-both-players.md);
- one identity per person for the whole video, across changeovers ([#43](https://github.com/LucasNobrega/Ricardovsky/issues/43)), from appearance (clothes colour) and the court half ✅ [TLD-0035](tld/0035-one-person-across-changeovers.md) step 1 (tested on a simulated changeover; a match video still to come);
- the player names the two people once ("me", "opponent") and the stats use those names ✅ [TLD-0035](tld/0035-one-person-across-changeovers.md) step 2 ("The player is" in Details; the Strokes step keeps only the player's strokes; the skeletons tagged).

Exit: both players tracked on the owner's match video, with identity kept across every changeover.

### 8 · Movement v2 🔨 in progress
It finishes the footwork list in 2D, from data that exists:
- split-step width (the feet apart at landing) ✅: metres through the court, hip widths without one; reaction time (from the opponent's hit to the first move), split-step timing against the opponent's hit;
- steps from the opponent's hit to the contact, per stroke and averaged; median and average speed;
- **a view without the video:** the skeleton over a plain court drawing, and the court map replaying the movement.

### 9 · Rallies + match stats 🔜
Points from the ball's events: a serve starts a point; it ends when the ball bounces twice, goes out or goes into the net.
- per point: who served, rally length, how it ended, who won it (the player confirms or fixes it, like strokes);
- **match stats:** first and second serve %, aces and double faults, serve placement, rough serve and ball speed (2D, from contact to bounce), where each stroke is hit from and lands, court coverage per player, rally-length distribution, points won by stroke and by rally length;
- a score sheet the player can correct, which also fixes the point boundaries.

### 10 · Strokes v2: fusion 🔨
[Four-fold evaluation by video](results.md#cross-validation-4-folds-by-video-2026-12-21) covered 16 recordings. Live detection F1 was 0.66 for fusion and hybrid and 0.68 for learned. On matched intervals, type accuracy was 50%, 76% and 79% respectively. Only two videos supplied timed contacts. Test performance by camera angle and player before choosing a model.

[Phase 10 experiments](stroke-experiments.md) cover P0 detection and features, P1 supervision and calibration, and P2 graph, masked reconstruction and multi-scale models. Implemented as opt-in candidates. Next, run paired validation and record per-view results.

[Fusion](tld/0016-strokes-v2-fusion.md) uses ball and pose cues to estimate contact. The [hybrid](tld/0033-hybrid-stroke-spotter.md) uses the temporal network for classification. Evaluate on player-disjoint phone recordings before changing defaults. Track which corrections are eligible for retraining ([#19](https://github.com/LucasNobrega/Ricardovsky/issues/19)).

### 11 · Swing metrics 2D ✅ implemented
Designed as motion, not frames: the racket tracked as a body held in the hand ([TLD-0028](tld/0028-racket-tracking.md)), and the player as a chain of segments whose angles, angular velocities and sequencing define each stroke's phases and measures ([TLD-0029](tld/0029-motion-model.md)).
Racket head speed uses an assumed 0.33 m head length for scale. Perspective and motion towards the net limit accuracy. Validate against independent measurements before using speed for coaching. Resolve the missing time scale on slow-motion uploads ([#69](https://github.com/LucasNobrega/Ricardovsky/issues/69)).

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
Accounts, private by default; sharing a session or a clip with a coach; upload from a phone (resumable); a GPU queue with several workers ([#26](https://github.com/LucasNobrega/Ricardovsky/issues/26)); hosting; data deletion. Footage of minors needs special care.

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

## Development tools
Alongside the phases, tools that make the next phase cheaper to build. Most of them feed the model loop in [mlops.md](mlops.md): label, export, train, evaluate, promote.

| Tool | Status | Feeds | Tickets |
|---|---|---|---|
| Training data page: frames labelled for a model, the racket first (box + 5 points, the current model's guess to correct) | ✅ done | 10, and every trained model | [TLD-0026](tld/0026-training-data-page.md) |
| Racket export, training and validation-based promotion | ✅ run 1 promoted, run 2 rejected | 5, 10, 11 | [TLD-0027](tld/0027-own-racket-dataset.md), [results](results.md) |
| Experiment isolation, run comparisons, promotion and rollback | ✅ implemented | 10 | [TLD-0036](tld/0036-experiment-management.md) |
| Split checks, reviewed ranges, analytics and correction provenance | ✅ implemented | 5, 6, 10 | [TLD-0037](tld/0037-evaluation-integrity.md), [Analytics](guide.md#analytics) |
| Next labelling tasks on the same page: the ball (a point), the court's 14 keypoints ([#22](https://github.com/LucasNobrega/Ricardovsky/issues/22)), stroke contact frames | 💡 idea | 5, 6, 10 | — |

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
