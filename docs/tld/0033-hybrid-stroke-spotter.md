# TLD-0033: Hybrid stroke spotter: fusion's when, the net's what

**Status:** Approved · step 1 implemented, step 2 open · **Date:** 2026-12-20 · **PR:** [#70](https://github.com/LucasNobrega/Ricardovsky/pull/70)

## Goal
Use each spotter for what it is good at. Results of [TLD-0031](0031-learned-stroke-spotter.md), on a video neither was tuned or trained on:

| Held out | Spotter | Finds the stroke (F1) | Names it right |
|---|---|---|---|
| Ferrer | fusion | **0.88** | 59% |
| | learned | 0.72 | **96%** |

Fusion finds the strokes and the net names them. The hybrid takes fusion's strokes, with their start, contact and end, and gives each one the net's class. The current goal is *what* a stroke is, and this is the cheapest step towards it.

## Scope
**In:**
- step 1: a `hybrid` spotter, its unit test, and its score next to `fusion` and `learned` on the held-out videos;
- step 2: an experiment, the rules' *when* as the net's input, kept only if it beats step 1.

**Out:**
- slow-motion videos (#69);
- a new model;
- more labels;
- the camera-angle test (it waits for a labelled court-level video).

## Design
`HybridStrokeSpotter(LearnedStrokeSpotter)`, registered as `hybrid`, adds no new parameters:
1. Fusion's `detect()` gives the strokes.
2. The net's probabilities are computed once over the whole video at 25 fps, as `learned` does.
3. Each stroke's class is the stroke type with the highest mean probability between its start and end, leaving out `none`.
   - Fusion's `unknown` is replaced too: the net is better at naming a stroke, including when the rules couldn't call it.
4. Without weights it falls back to fusion's classes and records that in `type_from`. A missing model file then never breaks the strokes step.

`type_from` (`net` or `rules`) joins `contact_from` on each stroke, so a stroke set says where each class came from.

### Step 2 (an experiment, after step 1): the rules' *when* as the net's input
The network gets the rules' "when" signals as extra channels per frame, at 25 fps, next to the pose:
- a peak at each fusion candidate contact (a Gaussian of 0.1 s);
- whether the ball turned there (`contact_from == "ball"`);
- the wrist speed `v`, in torso lengths per second.

They carry the ball and racket tracks, cleaned up, which the net doesn't see yet.

**Not the rules' class.** With 210 strokes the net would learn to copy it, and the rules look better on the videos they were tuned on (Indian Wells). That would pull it back to the rules' 59%. It's tried again once there are far more labels.

**The cost:** the net's input then depends on the rules' settings. They go into the model's `.json`, and a change to them means retraining.

**Kept only if** it beats step 1 on the same held-out runs: right time and right class, both videos.

**Default:** it stays `fusion`. Switching is one line, `[strokes] spotter = "hybrid"`, after `make train-strokes` on all the labels. The PR recommends switching if the held-out numbers below hold.

## Results (step 1, 2026-12-20)
Each net is trained on the other two labelled videos and scored on the held-out one (`make train-strokes ARGS="--test VIDEO"`). On Ferrer the labels are live, so a match is a contact inside the label.

| Held out | Spotter | Finds the stroke (F1) | Right type, of matched | Right time and type (F1) |
|---|---|---|---|---|
| Ferrer (176 live labels) | fusion | 0.88 | 89/151 (59%) | ≈ 0.52 |
| | learned | 0.72 | 128/133 (96%) | ≈ 0.69 |
| | **hybrid** | **0.88** | **145/151 (96%)** | **≈ 0.84** |
| Djokovic IW (16 contacts) | fusion | 0.91 | 14/15 | 0.85 |
| | learned | 0.69 | 12/12 | 0.69 |
| | **hybrid** | **0.91** | **15/15** | **0.91** |

- **Ferrer's last column is derived:** twice the right-type pairs over predictions plus labels. The evaluation prints the other columns.
- **Both criteria are met.** The hybrid finds the same strokes as fusion and names them as well as the net does.
- **Recommendation:** switch the default to `hybrid` once `make train-strokes` has run on all the labels. Without weights it falls back to fusion's types, so the switch is safe either way.
- **The usual caveat:** 3 broadcast videos and 2 players. More labelled videos will tell whether 96% holds.

### Speed training (#69, 2026-12-20)
Half the training crops are played at a random speed, up to 8× slower or faster (`make train-strokes ARGS="--speed 1"` turns it off). The test holds out Indian Wells and the slow-motion serve compilation; training is on Ferrer, Serve 2022 and two Roddick slow-motion clips, so almost no slow motion.

| Held out | Spotter | No speed training | Speed training |
|---|---|---|---|
| Indian Wells (normal speed) | learned: finds the stroke (F1) | 0.60 | **0.74** |
| | hybrid, fusion | 0.91 | 0.91 |
| Slow-motion serves (40 live labels) | learned: finds / right type | 0.55 / 31 of 39 | **0.57 / 35 of 40** |
| | hybrid: right type | 33 of 37 | 31 of 37 |
| | fusion: right type | 19 of 37 | 19 of 37 |

It's kept on: it helps the net on both speeds and costs nothing at normal speed. The slow-motion gaps are 2–4 strokes of 40, so the larger runs with more slow-motion videos in training are the real test. On slow motion, fusion's timing still finds the serves (0.60) because a serve's arm is fast even slowed down, but it names only half of them; the net names nearly all.

## Acceptance criteria
- [x] The held-out runs (Ferrer, Indian Wells): hybrid's stroke F1 equals fusion's, since the strokes are the same, and its right-type share is at least fusion's. The numbers are written here.
- [x] A unit test: fusion's strokes with a fake net. The class is the net's; with no weights, it's fusion's.
- [x] Step 2: the rules' *when* as input, scored against step 1. **Not kept**: no better (below).

## Results (step 2, 2026-12-20)
`make train-strokes ARGS="--cues"` adds three inputs per frame: a 0.1 s Gaussian peak at each of fusion's contacts, the same peak where the ball turned there, and the wrist speed. A model trained with them reads them when it detects; one without them is unchanged. Training now also has the poses of four slow-motion compilations. Held out:
- A: Indian Wells and the slow-motion serve compilation (40 live labels);
- B: Ferrer, now labelled live (no contact times), and the ATP backhand compilation.

| Held out | Spotter | Without cues | With cues |
|---|---|---|---|
| A: Indian Wells contacts (F1) | learned | **0.86** | 0.79 |
| | hybrid, fusion | 0.91 | 0.91 |
| A: finds the stroke (span F1) / right type | learned | 0.61 / 40 of 40 | 0.63 / 40 of 41 |
| | hybrid | 0.52 / 36 of 37 | 0.52 / 37 of 37 |
| B: finds the stroke (span F1) / right type | learned | **0.79** / 172 of 181 | 0.77 / 172 of 180 |
| | hybrid | 0.81 / 154 of 159 | 0.81 / 155 of 159 |
| | fusion | 0.81 / 89 of 159 | |

The cues don't help, so they stay off. `--cues` stays as an option ("keep every algorithm"), to try again with far more labels. What did help was more data. With the slow-motion poses, the net alone found Indian Wells' contacts at 0.86 (0.74 before), close to fusion's 0.91. On slow motion it finds strokes better than fusion's timing does (0.61 vs 0.52), since the rules' wrist-speed thresholds expect real speed.

Speed training (#69) with this data, `--speed 8` vs `--speed 1`:
- pair A (with the backhand slow-motion compilation held out): Indian Wells contacts 0.86 vs 0.67, spans 0.64 vs 0.57, types 58 of 58 vs 49 of 50;
- pair B: 0.79 vs 0.81, types 172 of 181 vs 179 of 192.

It stays on.

## Rollout and rollback
Opt-in through `[strokes] spotter`; `"fusion"` goes back.
