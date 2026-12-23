# TLD-0045: A narrower ball network, taught by today's

**Status:** Implemented, the full training run still to do · **Date:** 2026-12-23 · **PR:** [#155](https://github.com/LucasNobrega/Ricardovsky/pull/155) · **Issue:** [#141](https://github.com/LucasNobrega/Ricardovsky/issues/141)

## Goal
The ball network is the slowest part of the pipeline: 65 of about 140 ms per measured frame on the GTX 1060. Train a narrower TrackNetV3 on RacketVision's tennis clips with today's network as teacher, selectable beside it. Follows [TLD-0040](0040-every-second-frame.md) (every second frame) and [TLD-0011](0011-ball-and-racket-tracking.md) (the network).

**Lowest F1 the narrower network may have:** agreed on 23 December 2026, see below.

## What width buys
Measured on the CPU (2 threads, one picture, median of 5); the GPU was not free.

| d | Parameters | Multiply-adds | CPU ms | GTX 1060 ms, **estimated** (range) | Whole measured frame, estimated |
|---|---|---|---|---|---|
| **64, today** | 11.33 M | 112.7 G | 2341 | 65 (measured) | 140 |
| 48 | 6.38 M | 63.7 G | 1417 | 39 (37 to 49) | 114 |
| **32, proposed** | 2.84 M | 28.5 G | 693 | 19 (16 to 33) | 94 |
| 24 | 1.60 M | 16.2 G | 405 | 11 (9 to 25) | 86 |
| 16 | 0.71 M | 7.3 G | 197 | 5 (4 to 17) | 80 |

The estimate is 65 ms times the CPU's ratio. The range goes from the ratio of multiply-adds to the ratio of values written to memory, the slowest a narrow network can turn out. `make eval-ball` prints the real ms per frame.

**d = 32.** It takes most of what there is to take: the next step down saves about 8 ms more of 140, for 44 % fewer parameters to see a 3 px ball with. `--width 24` is one option away if 32 passes with room to spare.

## Lowest acceptable F1
Agreed: **at most 0.02 under today's network, both measured with `make eval-ball` on the 43 test clips.** The new command does not repeat the 0.918 of TLD-0011, so the limit is on the command's scale:

| | TLD-0011, TLD-0040 | `make eval-ball` | Lowest accepted |
|---|---|---|---|
| Every frame measured | 0.918 | 0.900, on 2 in 3 of the labels (CPU) | **0.880** |
| Frames between two measured ones (`--skipped`) | 0.881, on 16 clips | not run yet | **0.02 under that** |

- **The command is right where it can be checked:** on the 16 clips of TLD-0040 it gives today's network 0.927, against 0.928 there. The other 27 clips are harder. How TLD-0011 got 0.918 on all 43 was not kept; a background from the whole clip does not explain it (tried on 4 of the worst clips).
- **First, on the GPU, about 10 minutes:** `make eval-ball` and `make eval-ball ARGS=--skipped` for today's network on every label. Both limits move with what they say.
- **Why 0.02.** A 60 fps video today has half its frames measured and half estimated, and an estimated frame scores 0.047 less: 0.024 less on average. A network at most 0.02 worse, asked on every frame, is still a little better than that, and at about 19 ms faster than 65 ms on every second frame. So within 0.02 there is a way to lose nothing at 60 fps. (It would need its own setting: `max_fps` moves the pose and the racket too.)
- **Why not less.** At 25 and 30 fps it costs one ball in 50, and the test set itself is only good to about 0.01 (1947 visible balls in 43 clips).
- **Below the limit** it stays selectable and today's stays the default. The default changes only with the owner's agreement, whatever the score.

## Design
```
make train-ball                          prepare -> train -> best by validation F1 -> data/models/ball-runs/ball-tracknet-d32.pt + .json
kaggle/train_ball.py                     the same module, pasted into a notebook
make eval-ball ARGS="--weights ..."      F1 on the 43 test clips and ms per frame; no --weights: today's network
[ball] weights = "ball-runs/ball-tracknet-d32.pt"   the app uses it; "" = today's (default)
```
- **Same network, same input.** The width is read from the weights file, so any width loads in the app's detector, in both pipelines. A missing file fails the job and names the file and the command that makes it. The objects file records the file's name and SHA-256.
- **Data:** RacketVision's own splits, by match: 350 clips to train (17,494 labelled frames), 38 to validate (1,900). The labels and the validation clips were not on disk; the script fetches what is missing at the pinned revision. The 43 test clips are never opened by it.
- **Prepared once:** each labelled frame's input, made by the app's own `Background`, and the teacher's heatmap: about 7 GB of pictures. So the teacher runs once, not in every epoch.
- **Start:** the teacher's own channels, not random weights: in each layer those its batch norm lets through most. In the last layer a quarter of the places go to the channels that say "ball". The teacher has 11 of those among 64, all weak, and without them no answer can pass 0.45, under the detector's threshold of 0.5.
- **Loss:** the label's Gaussian plus the teacher's heatmap, both as cross-entropy weighted by the squared error. Where the teacher contradicts the label, only the label counts.
- **Before each validation** the batch norms' averages are taken again over 256 unchanged training pictures. With the averages of the changed ones, darker and zoomed in, a net that had found every ball stayed under the threshold on plain pictures.
- **Changes to the pictures**, the same for the background and the 4 frames: mirrored, zoomed in up to 1.25x with the ball inside, darker or slightly brighter. No crop without the ball, no zoom out, no blur: they would hide it.
- **After a cut** the same command goes on from the last finished epoch. On Kaggle the last run's Output is added as input.

| Default | Why |
|---|---|
| `--epochs 30` | the published settings say 2; about what fits in the hours |
| `--hours 8` | one Kaggle run, preparation included; the learning rate reaches 0 at the first of the two limits |
| `--batch` 16 on a T4, 8 on the GTX 1060 | what fits in 16 GB in fp16 and in 6 GB in fp32, by estimate |
| `--lr 0.001`, Adam | what the published network was trained with |
| `--teacher-weight 1` | labels and teacher count the same: neither is known to be better |
| Gaussian of 3.5 px | the published network's own target: label and teacher pass 0.5, the detector's threshold, at the same distance from the ball |

## Checked on the CPU
**The whole chain on real clips:** d = 16, 150 pictures from 3 clips to train, 150 from 3 other matches to validate, 2 threads of a busy machine: 14 minutes to prepare, nearly all of it the teacher, and 4 per epoch of 37 steps. Over 5 epochs the loss on the labels fell from 383 to 68, on the teacher from 361 to 63, and validation F1 rose from 0.305 to 0.676 (the teacher: 0.936). `eval-ball` gave these weights 0.735 on the first 6 test clips, and the app's detector ran them on one. The full run has 117 times the pictures and twice the width.

**The start**, on 64 px windows around the ball: 56 clips to train, 98 windows of 14 others to test, d = 16, 16 windows a step.

| Start | Right after 200 steps | After 800 |
|---|---|---|
| random weights | 0 % | 82 % |
| the strongest channels | 0 % | 96 % |
| the same, with places for "ball" | 96 % | 96 % |

The second start looked fine here and scored 0 on whole pictures, ten epochs long.

## Other savings looked at
| Idea | Finding |
|---|---|
| Work repeated between overlapping windows | none to save: the first layer mixes the background and the 4 frames at once, so nothing after it repeats. The background's part of that layer is under 1 % of the multiply-adds |
| Batch norm folded into the convolutions | same speed on the CPU (197 and 200 ms at d = 16), and the output changes in the 8th decimal |
| Median sorted as bytes, not floats | same result, 379 against 455 ms per median on the CPU, one a second of video. To be measured on the GPU before it is worth a change |
| Full-size layers | the two layers at each end work at 512 x 288 and are a quarter of the multiply-adds. Halving them is another network, not another width |

Nothing implemented: no idea both keeps the output identical and is known to save time on the GPU.

## Alternatives considered
- **Train on the labels only:** `--teacher-weight 0`. The teacher shows how wide and how sure to be, the labels only where.
- **Frames without a label, teacher only:** seven times the pictures, of the same rallies. Worth adding if validation stops improving early.
- **A registered detector of its own:** the default pipeline picks its detector itself (`tracknet_frame`), so a name in `[ball] detector` would do nothing there. A weights setting works in both.

## Risks
- RacketVision is broadcast footage. A narrower network may lose more than today's on low amateur cameras, and no labels of ours show it. Compare ball coverage on a few of our videos before changing the default.
- The Kaggle time is an estimate. The log gives the hours after each epoch, and the time limit holds either way. If validation F1 is still under 0.6 after two epochs, stop the run and keep the quota: the CPU check above got there with 150 pictures.

## Acceptance criteria
- [x] `tests/test_ball_train.py`: on synthetic clips the loss falls, a cut run goes on, the weights load in the detector and score, a missing file says so
- [x] a run on real clips on the CPU does the same
- [x] the owner agrees on the lowest F1
- [ ] one full run; F1 on validation, then once on the 43 test clips, against the limits
- [ ] ms per frame and GPU memory on the GTX 1060
