# Local setup and operator guide

[Product overview](../README.md) · [Roadmap](roadmap.md)

| Directory | What | Runs in |
|---|---|---|
| `web/` | Home, Strokes, Racket and Analytics (vanilla JS, no build step) | the browser |
| `src/ricardovsky/api/` | FastAPI app and its API | Docker image (`make deploy`), `.venv-app` |
| `src/ricardovsky/` `config.py`, `storage/`, `domain/` | settings, SQLite access and the `data/` layout, the court model; stdlib only | both |
| `src/ricardovsky/worker/` | runs the queued jobs (a systemd user service `make deploy` starts) or one file (`make pose`) | host `.venv`, GPU |
| `src/ricardovsky/engines/` | pose, court, ball, racket, strokes | host `.venv`, GPU |
| `tests/` | `python -m tests.<name>` from the repo root (`make test`) | both |

## Setup

Use Python 3.12+, Docker Compose, Make and a Linux systemd user session for the managed worker. Run commands from the repository root. The engine runs on the host. Check your GPU and PyTorch compatibility before installing.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-engine.txt
.venv/bin/pip install --no-deps -e .   # the ricardovsky package (src/), editable
```

Only for GTX 10xx (Pascal) hardware

```bash
# newest torch wheels dropped it, use the CUDA 12.6 build
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 --force-reinstall
```

## Usage

**Check for active jobs before deploying.** Both `make deploy` and `make dev` restart the worker. Interrupted jobs need a retry.

**Stroke training now saves a candidate.** See [stroke experiments](#stroke-experiments) for comparison, promotion and rollback.

```bash
make deploy                                      # the web app, then the worker as a systemd user service on this PC
make worker-logs                                 # follow the worker's log
make worker                                      # the worker in the foreground, for debugging (stop the service first)
make pose VIDEO=data/match.mp4                   # -> data/poses/match.mp4.json (near player's keypoints; no DB, so no court: the far player comes from the Body pose job)
make eval-strokes                                # stroke spotting vs your labels: a markdown report (ARGS="--spotter rules": v1)
make eval-racket                                 # racket tracking vs RacketVision's test labels (ARGS="--tracker interp"; GPU once)
make eval-ball                                   # the ball network vs RacketVision's test labels, and its ms per frame (ARGS="--weights ball-runs/ball-tracknet-d32.pt": another one)
make train-ball                                  # a narrower ball network with today's as teacher (TLD-0045; GPU, up to 8 h; kaggle/train_ball.py says how on Kaggle)
make dataset-racket                              # the Racket page's labels, grouped when frozen (TLD-0027)
make train-racket                                # racket keypoints (TLD-0011): fine-tune on RacketVision tennis + ours (GPU, up to 8 h); selected on validation
make kaggle-train                                # ... or on a free Kaggle GPU: uploads our labels and starts the run (ARGS=--resume after a failed start)
make kaggle-status                               # how that run is going; when it has ended, downloads and checks the weights
make kaggle-racket                               # once, before the first kaggle-train: the zip to upload as the private Kaggle dataset racket-data
make train-racket ARGS="--weights racket-best.pt"  # score Kaggle's weights against the current model, promote only if better
.venv/bin/python -m ricardovsky.worker pose match.mp4 -o out.json --render out.mp4   # same, plus a video with the skeleton burned in
.venv/bin/python -m tests.test_pose             # stitching, smoothing and JSON contract self-check
.venv/bin/python -m tests.test_worker           # worker: claim, cancel, crash recovery, atomic write (no GPU)
```

The worker runs the jobs queued from the Pipeline panel (body pose, court, ball, strokes). It runs in the host `.venv` (the app container has no torch and Docker here has no GPU) and shares `data/ricardovsky.db` with the app. `make deploy` starts the app, which migrates the DB, then installs and restarts the worker as the systemd user service `ricardovsky-worker`: it restarts after a crash, and `make down` stops it. A deploy restarts it, so a job running at that moment fails and needs a Retry. Where it runs is `[worker] host` in `ricardovsky.toml`; only `"local"` (this PC) for now ([TLD-0013](tld/0013-managed-worker.md)). A user service starts at login; to start it at boot like the app, run once `sudo loginctl enable-linger $USER`. Only one worker runs per `data/`, so stop the service (`systemctl --user stop ricardovsky-worker`) before `make worker` ([TLD-0007](tld/0007-video-pipeline-runs.md)).

**Run all steps** on the Pipeline panel queues Body pose, Ball and racket and Strokes for the open video. On Home, tick several videos to queue them one after the other. Tick **Find the court first** to run Court before them: a court already found is used without it, and the step is slow where there is none to find. The time shown is rough, from the last runs. If a step fails or is cancelled, the queued steps that need its result are cancelled and say why; the other videos go on. **Cancel all queued** empties the queue and leaves the running step alone. Design: [TLD-0043](tld/0043-run-all-steps.md).

The **Pipeline** panel shows how long each completed step ran, excluding queue time. A speed of **2.00× real time** means the step processed a 10-second clip in 5 seconds. Speed uses the full clip duration even when a step samples frames.

The JSON format and the near-player rule are described in [docs/architecture.md](architecture.md#pipeline). In the rendered video, blue is the player's left side, orange the right side, and the green dots are the raw detections before smoothing.

## Choosing what to label

- In **Strokes**, record the player's orientation separately from camera placement. Select the recording category and enter a known slowdown factor (4 for quarter speed). Leave mixed or unknown speeds blank. These fields describe the clip and do not rescale timing. Use the player view and recording filters in **Analytics → Dataset** to compare annotation coverage.
- In **Racket → Frames**, choose **Active learning**. This samples a lightly labelled training video with saved racket tracks, then prefers isolated gaps, interpolated frames and keypoint confidence near 0.5. The frame header gives the reason. This heuristic uses no live inference. Pending and completed frames exclude nearby samples and skipped frames stay out. Switch to Anywhere for a random comparison. Active sampling follows the frozen training group or the exporter's filename assignment before split planning. A draft blocks active sampling.
- To correct automatic strokes, use **Copy** in Strokes, edit the manual copy and select **Set as best**. The next training run reads the best manual set, falling back to the newest manual set. Frozen runs respect training groups and reviewed intervals. No correction starts training or promotes a checkpoint. Check **Analytics → Stroke corrections** for changes in the selected copies. Repeated edits count separately. Direct edits to automatic sets stay outside training.
- **Racket failure analysis** compares the most recent validation candidate to the previous detector. New detector validation runs save aggregate counts in `models/racket-validation.json`. Each box matches at most once, by descending IoU at 0.5 or above. Size uses the longest exported box dimension. Visible and hidden PCK count missed boxes as failures and ignore unplaced points. Confidence bands measure precision on returned boxes, including false detections on empty frames. The original model promotion metric remains unchanged. Local figures require the matching export and split.

## Analytics

Open [Analytics](http://localhost:8000/analytics) in the navigation bar. **Refresh** reads the latest saved labels and experiments. It does not start the worker or rerun a model.

- **Dataset** shows one manual set per recording, including annotations outside the reviewed windows. Filter by camera or frozen partition. Use **Recording review** to find missing details, unlabelled clips or live-only labels. Select a filename to open it in Strokes. Review the suggestions before collecting more examples.
- **Experiments** shows saved frame metrics and event scores. Choose a second run to compare. Differences appear only for compatible evaluation inputs. In **Error analysis**, choose a method and inspect the lowest joint F1 first. Missed strokes are unmatched labels, extras are unmatched predictions, and wrong types are matched events with different classes. Choose a recording to inspect its confusion matrix. New holdout runs save timed-only and combined matrices. Older reports show separate timed and live rows where available. A dash means the count was unavailable.
- **Stroke failures**, at the top of Experiments, shows where the last `make check-strokes` failed, by video, player, camera, player view, stroke type, or camera and type ([TLD-0047](tld/0047-stroke-failures.md)). Run `make check-strokes` again after a training or after correcting labels. The groups are only as good as the video details: fill in the player, camera and player view on the Strokes page.
- **Dataset split** shows independent groups, review coverage, and the last local racket export. Warnings highlight single-recording validation, missing reviews and the configured racket promotion threshold. The export may predate your latest annotations. Counts are independent of page filters. The dashboard omits its stroke labels and filenames. Resolve any unfinished draft or stale split before using Analytics.

See [metric definitions](tld/0038-analytics.md) for denominators and limitations.

## Mark reviewed footage

In **Strokes → Reviewed intervals**, use **Start here** and **End here** at the playhead or enter seconds. Choose **Save interval**. Select a saved range to seek to its start or **Remove** to delete it. Ranges include the start and exclude the end. Adjacent ranges merge. Overlaps and boundaries through manual strokes are rejected. Include only fully checked footage, including quiet stretches. Check the best manual set, or the newest manual set if no manual set is best.

Before split planning, saves go to `<data>/splits/reviewed.json`. Initialization copies them into the inventory. Once a draft exists, saves update its `reviewed` field. Close external editors before editing the draft in the browser. Frozen coverage is read-only and reserved test intervals are hidden. Exploratory runs keep their original full-recording assumptions. Freeze the split to apply reviewed windows to training and evaluation.

## Freeze a dataset

For a benchmark, reserve new players and matches before comparing models. Keep all split files private. The following commands read metadata and annotations without training or opening videos.

1. Run `make split-dataset ARGS=--init`. Open `<data>/splits/recordings.json`. Remove entries outside this study (with `--by footage` they would train). Leave the database fields `player_id` and `duration_s` untouched.
2. Give every participant a consistent pseudonym in `players`. Reuse a session ID for simultaneous cameras and a source ID for clips from one match. Fill in `reviewed` with fully checked ranges in seconds, including stretches without strokes. Use `[]` for racket-only clips. A reviewed range with no manual strokes counts as negative footage. With `[]` everywhere, labelled stroke recordings count whole, as without a split.
3. Preview with `make split-dataset ARGS="--seed 7"`. Check the printed groups, players, recordings and reviewed seconds. Leave `split` null for automatic assignment or pin `train`, `validation` or `test`. Shared players, sessions or sources stay together. When compilations join most of the library that way, add `--by footage` here and in step 4: only sessions and sources stay together ([TLD-0046](tld/0046-frozen-evaluation.md)). At least three independent groups are required.
4. Run `make split-dataset ARGS="--seed 7 --freeze"` with the same seed. This creates `<data>/splits/frozen.json` once. Use `make split-dataset` to inspect it. Archive the entire splits directory and reports before starting a different study.

One inventory entry might look like this.

```json
{
  "practice.mp4": {
    "player_id": 4, "duration_s": 120.0,
    "players": ["player-4", "player-9"],
    "session": "practice-12", "source": "practice-12",
    "reviewed": [[0, 35], [50, 100]], "split": null
  }
}
```

Draft files block routine training until frozen. With a frozen split, only listed recordings participate. Frozen `--by footage`, a video added later joins train: do not add another upload of an evaluation recording. Training uses train, and `make eval-strokes` uses validation. Learn or compare on these partitions only. Train and promote a matching model before evaluating learned or hybrid spotting. Re-export racket labels with `make dataset-racket` before racket training. For imported Kaggle weights, keep the matching `racket-best.json` beside `racket-best.pt`.

**After selecting the model**, use `make eval-strokes ARGS="--final --out final.md"` for the reserved stroke test or `make final-racket` for the promoted detector. These run inference. Keep the test out of future tuning. See [TLD-0037](tld/0037-evaluation-integrity.md) for scoring rules and limitations.

## Stroke experiments

See [Phase 10 stroke experiments](stroke-experiments.md) for decoding options, model variants, calibration and training review queues.

With a frozen split use `make experiment-strokes ARGS="--seed 7"` or `make train-strokes`. The manual holdout flags below are for exploratory runs without a split file.

Both training commands write a unique run under `<data>/experiments/strokes/`. Even a full-data run leaves the default model alone. Replace VIDEO with a labelled filename and A and B with printed run IDs.

```bash
make experiment-strokes ARGS="--test VIDEO --seed 7"
make experiment-strokes ARGS="--test VIDEO --seed 7 --cues"
make train-strokes ARGS="--test-camera side"   # hold out all usable side-view clips
make train-strokes                             # fit on all eligible videos
```

These commands read existing poses and manual labels. Training runs directly in the foreground. A missing requested video, empty requested camera split or empty training split fails before fitting. To export an extra copy, add `--out data/exports/candidate.pt` to ARGS. Choose a new filename outside the managed models and experiments directories. Both the checkpoint and JSON sidecar must be absent.

### Inspect without training

```bash
make experiments
make experiments ARGS="A"
make compare-experiments ARGS="A B"
```

Read per-frame accuracy and class F1 in `manifest.json`. Compare in argument order. A dash means unavailable. The command only computes accuracy differences for matching holdout fingerprints, split plans and protocols. For contact and live-interval scores, read `report.md` in each held-out run. Keep these files private because they include filenames.

### Switch default stroke weights

```bash
make promote-model ARGS="A"
make rollback-model
```

Promotion verifies the saved checkpoint and installs it as `<data>/models/strokes-tcn.pt`. This is an operator decision, including for holdout candidates. Review the split and scores first. Rollback swaps the last two states, including legacy files or an initially absent model. Keep the hidden `.history` folder and the release metadata alongside the weights.

The commands leave queue state, running services, the selected spotter and custom weights paths alone. An engine with a cached network keeps it until recreated. Plan the switch between sessions. See [TLD-0036](tld/0036-experiment-management.md) for recovery details.

## Web application

Video library + stroke API ([TLD-0002](tld/0002-video-database.md)): drop videos into `data/` (gitignored, bind-mounted into the container); metadata and strokes live in `data/ricardovsky.db` (SQLite). Runs in a container, no torch:

```bash
make deploy    # build, start, wait until healthy -> http://localhost:8000
make dev       # same container, src/ and web/ bind-mounted + uvicorn --reload (edits show up live)
make status    # container state + health
make logs      # follow logs
make restart   # down + deploy
make down      # stop
make venv-app  # once: .venv-app for the web app tests (opencv-python-headless clashes with .venv)
make test      # Ruff, Python modules and JavaScript checks (requires Node.js)
```

Open [localhost:8000](http://localhost:8000). **Upload video** on Home adds a file to `data/` (`.mp4`, `.webm` or `.mov`, up to 1 GB by default). **How to film** under it says where to put the camera (behind the baseline, 2 m or more up, the whole court in the picture), and after an upload the Strokes page checks the camera on a few frames and says what to change; **Check camera** there runs it again ([TLD-0025](tld/0025-capture-guide.md)).

### Library and search

**Home** lists the videos with their labelling progress and stroke totals; **Label** on a row opens the **Strokes** page (`/label?video=<id>`). The search bar under the nav switches video: type any words of the name, player, tournament or year, in any order, accents and a typo forgiven, then `↓` and `Enter`; `/` jumps to it ([TLD-0003](tld/0003-video-library-player.md), [TLD-0004](tld/0004-stroke-labeling.md), [TLD-0005](tld/0005-home-and-labelling-pages.md)).

### Manual and live labels

Open **Keyboard shortcuts · Edit** below the viewer to remap playback, marks, stroke types, replay and live holds. Choose **Save shortcuts** to apply them in this browser. To go back, choose **Restore defaults** and save. A live hold takes priority over a mark on the same key while Live is on. Other conflicts block saving. The guide uses the defaults.

Label strokes in the panel beside the video: pause, step with `,` / `.`, press `Q` at the start, `W` at contact, `E` at the end, a number `1`–`9` for the type, then `Enter`. **Delete last** (`Backspace`) deletes the last stroke you added, live or by hand. Or press `L` for **Live** and hold a key through each stroke while the video plays: `Q` backhand, `W` serve, `E` forehand, `A` / `D` backhand / forehand slice, `S` anything else ([TLD-0030](tld/0030-live-stroke-labelling.md)).

### Choosing the player

Body pose follows one near player per camera shot: the largest person who moves like a player. With a calibrated court, people on the far half are left out, and the far player is the largest person there in each frame. A coach or spectator in the picture at the same time is not taken for the player, even nearer the camera. While the player is hidden or out of the picture there is no pose. It can still be wrong when a coach walks in just as the player leaves, or moves more than the player ([TLD-0042](tld/0042-follow-one-player.md)).

To follow one person instead ([TLD-0041](tld/0041-select-the-player.md)):

1. Stop on a clear frame and choose **Select player** on the picture. Everybody detected in the frame gets a box and a letter. Step to another frame if the player has none.
2. Click the player, or choose the letter under the picture. `Esc` cancels. **Select far player** does the same for the person across the net, and requires Court.
3. Run **Body pose** again, then **Ball and racket**, then **Strokes**. The selection wins over size: when the player is lost, the track has a gap and nobody else takes over.
4. A camera cut or somebody in front can end the tracking. The job's message and the line under the picture say for how long the player is lost, and **Go to next gap** goes there. Select the player again and rerun.
5. When a selection is on nobody the tracker knows, the job's message says which one. When all of them are, Body pose fails and the earlier pose stays. Right after a camera cut nobody is tracked yet: select half a second later.

The same line lists the selections: go to one, or remove it with **×**. To change to another person, tick **Another player** while selecting. **Back to automatic** clears them all; run the steps again to apply it.

Boxes need a pose file that lists everybody, which the default `baseline` pipeline writes. On an older file, or before the first Body pose, a click on the picture still works.

To go back to the largest person in each frame, set `automatic = "frame"` in `[pose]`.

With `pipeline = "motion"`, the default in `[pose]` is `stitcher = "largest"`. Existing configurations that explicitly set `stitcher = "height"` keep the earlier track-based strategy.

### Motion

**Motion**, under the court map, draws the stroke under the playhead as a body chain: when the pelvis, trunk, elbow and racket each turn fastest, with head speed, racket drop, lag, contact point and finish ([TLD-0029](tld/0029-motion-model.md)).

### Review strokes

`make check-strokes` finds where the labels and the stroke detector disagree. It trains four temporary models on the CPU and reads each video with the one that never saw it. The active model does not change. Videos with nobody tracked are skipped.

**Review** (`/review`) then shows one clip at a time ([TLD-0039](tld/0039-stroke-review-queue.md)). `Enter` accepts, `X` rejects, `1`–`9` picks another type, and `Q` `W` `E` set the start, contact and end to the frame shown. `S` skips and `Z` undoes. Answers correct the manual set used for training. A later check does not ask again about a stroke already answered.

### Training data

**Racket** (`/training`) labels frames for the models: each racket in a frame boxed with its 5 points, starting from the model's guess; `N` saves and shows the next frame, `0` saves a frame with no racket in it ([TLD-0026](tld/0026-training-data-page.md)). Right-click a point to remove just that point. Select a racket to place, hide, show or remove points by name. Hide keeps the estimated location of an obscured point. Remove leaves it unlabelled. When the edge of the frame cuts the racket, press `O` for room around the frame and place the missing points where they would be. Those points are left out of training, and the box covers only the visible part. Use `Z` to undo, `R` to reset zoom and `Esc` to stop placing. **Delete** removes the whole selected racket. See **Keys and mouse** on the page.

### Stroke sets

Each video can hold several **stroke sets** ([TLD-0012](tld/0012-stroke-sets.md)): your labels, and one per run of the Strokes step on the Pipeline panel. Pick one to view and edit, compare it with another, and mark the best one; Home counts the best.

Under **Strokes in this set**, use **Show** to see counts by type and narrow the replay list. Choose **Forehand** and click a stroke to replay it. Check **In video order** to review strokes from the start of the recording. By default, the newest additions appear first. The timeline still shows the entire set.

Use **Previous (P)** and **Next (N)** to jump between strokes in the displayed order. The counter shows your position within the filter. If no visible stroke is selected, **Next** starts at the first match. Navigation stops at either end. Turn on **Loop** while playing to repeat each stroke until you move on.

### Court editing

**Court** on the Pipeline panel finds the court in every camera shot; the Court layer draws it over the video, with the net and the court division under it, and **Edit court** lets you drag its points where the lines really are: the court re-fits, and a re-run keeps your edits ([TLD-0014](tld/0014-court-geometry.md)).

### Object tracking

**Ball and racket** (after Body pose) tracks the ball and finds its bounces, and the near player's racket once `make train-racket` has made its weights (it downloads RacketVision's tennis clips, ~1.8 GB, MIT, into `data/datasets/`); the Ball layer draws the ball with a short trail, hollow where it was filled in between detections, the Racket layer the racket's head and handle. Its first run downloads the model weights (44 MB, [RacketVision](https://github.com/OrcustD/RacketVision), MIT) into `data/models/` ([TLD-0011](tld/0011-ball-and-racket-tracking.md)).

### Configuration

### Experimental vision algorithms

The [vision backlog](roadmap.md#vision-algorithm-backlog) lists the validation criteria. These options reuse existing weights. Enable one change at a time in the matching sections of `ricardovsky.toml`. The example file keeps the original defaults.

| Section | Experiment | Restore baseline | Step to rerun |
|---|---|---|---|
| `[racket]` | `detector = "guided"` | `detector = "yolo"` | Ball and racket |
| `[ball]` | `picker = "kalman"` | `picker = "nearest"` | Ball and racket |
| `[ball]` | `tracker = "ballistic"` | `tracker = "quadratic"` | Ball and racket |
| `[pose]` | `smoother = "adaptive"` | `smoother = "savitzky_golay"` | Body pose, then Ball and racket |

The worker reads settings at startup. Use a separate data copy for comparisons because analysis replaces the pose and objects files. Run Strokes again to measure downstream effects. Record model versions, settings, recording IDs and latency. Keep the same reviewed validation windows for each method.

- **Guided detection** sizes the search from the racket arm and torso. With an unknown hand it covers both usable wrists. If the crop is unusable the detector runs full frame. If the selector finds no reachable handle it retries full frame unless `[racket.guided] retry = false`. A retry costs a second inference. The final selector still requires a visible arm. Compare held rackets on the same frames. RacketVision's tracking benchmark infers handedness, so check the denominator before comparing results. Experimental runs of `make eval-racket` use a separate cache keyed by model, settings and dataset path. The first run needs inference. The original full-frame baseline retains its legacy cache, so verify the weights used to create it.
- **Ball association** uses a 3D extended Kalman filter (EKF) when the court is calibrated. Run Court first and check the 14 landmarks. The model uses the 10.97 × 23.77 m doubles court, with its origin at net centre, x right, y towards the far baseline and z up. It predicts position and velocity under gravity, projects into the moving camera and scores candidates by prediction uncertainty and detector confidence. A second consistent observation can establish a new direction after a turn.
  - A single pixel gives a viewing ray. The initial depth uses a broad prior around the court centre at 1.5 m height. Depth and height remain uncertain, especially on short flights. The objects file keeps measured pixels and confidence. The internal XYZ estimates are unsuitable for line calls or speed readings.
  - Without a usable camera the picker falls back to the 2D constant-acceleration filter. The camera fit assumes square pixels and a centred principal point. Fits with a landmark RMS error above 1% of image width are rejected. Check `params.ball_camera_frames` in the objects file for calibrated and unavailable frame counts among frames queried after static filtering.
  - To isolate the benefit of court geometry, compare `[ball.kalman] use_court = true` (default) against `false` with `picker = "kalman"` and the same flight tracker. Compare reappearance errors after occlusions and hit/bounce recall separately for static and moving cameras.
- **Ballistic reconstruction** anchors a short gap to its observed endpoints and estimates curvature from nearby detections within the flight. It rejects excessive speeds and disagreement with the flight fit. Filled positions keep null confidence. Neither method predicts through known camera cuts.
- **Adaptive pose** uses projected upper bounds for upper arms, forearms, thighs and shins within each uninterrupted player track. It allows limbs to look shorter as the player turns. During fast motion it gives more weight to confident observations. Segments without a measurable torso use the original smoother.

**Settings** ([TLD-0008](tld/0008-application-configuration.md)): use `ricardovsky.example.toml` as a reference and set only the keys you change in `ricardovsky.toml` (upload limit, playback speeds, layer defaults, skeleton thickness, pose parameters). An env var overrides a key: `RICARDOVSKY_POSE_CONF=0.4`. Every algorithm stays available: each engine section names the one to use (`[racket] tracker = "held"`, `"interp"` or `"none"`; `[strokes] spotter = "fusion"`, `"rules"`, `"learned"` or `"hybrid"`), and switching back is that one line, with the other algorithms' settings left in place. `[racket.interp]` (a table per algorithm) holds values for one algorithm only. To compare without editing: `RICARDOVSKY_RACKET_TRACKER=interp make eval-racket`. The host port (`[server]`) and the folders (`[paths]`) are settings too: `[paths] videos = "/path/on/a/big/disk"` keeps the videos and uploads there and the rest in `data/`; `make`, the app and the worker all read them. Restart after a change: `make restart`, and the worker. A bad value stops the app or worker with a message naming the file or variable, the key and what was expected.

## CI/CD

GitHub Actions ([ci.yml](../.github/workflows/ci.yml)): every PR runs ruff + the pose engine and worker self-checks (`engine` job, CPU torch) + the API tests (`tests/test_api.py`) and smoke-tests the web container; pushes to `main` also publish `ghcr.io/lucasnobrega/ricardovsky-web`. Design: [TLD-0001](tld/0001-ci-cd.md).
