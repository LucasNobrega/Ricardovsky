# TLD-0006: Body skeleton overlay

**Status:** Implemented · **Date:** 2026-12-17 · **PR:** #8

## Goal

Draw the near player's skeleton over the video on the Labelling page, following the body frame by frame: head, shoulders, elbows, wrists (the hands), hips, knees and ankles.

Roadmap: this joins phase 1 (body tracking, `track.py`) to phase 4 (web app). It also fixes the known weak spot of phase 1, a tracker id switch that loses the player. It is the base for phase 5 (measuring jitter and coverage) and phase 6 (lifting the skeleton to 3D).

## Scope

**In:**
- offline pose extraction per video, saved to a file;
- stitching the near player across tracker id switches;
- an API route that serves the file;
- a canvas skeleton synced to the frame on screen;
- a toggle between raw and smoothed points.

**Out:**
- the racquet (phase 3);
- the far player;
- feet and finger keypoints (COCO-17 stops at the wrists and ankles; Halpe-26 feet are phase 2, a later TLD);
- running pose from the browser (a button that starts a GPU job);
- storing keypoints in SQLite;
- accuracy numbers against hand labels (phase 5).

## Design

```mermaid
flowchart LR
  V[data/clip.mp4] -->|make pose VIDEO=…<br/>host .venv, GPU| T[track.py<br/>detect → stitch → smooth]
  T --> J[data/poses/clip.mp4.json]
  J -->|GET /api/videos/id/pose| A[FastAPI, container]
  A --> L[label.js<br/>canvas in #overlay]
  L -->|requestVideoFrameCallback<br/>frame i = round mediaTime·fps| L
```

**Where it runs.** Pose runs on the host (`.venv`: torch cu126, GTX 1060), never in the app container: the container stays small and GPU-free. Run it with `make pose VIDEO=data/clip.mp4`. It writes `data/poses/<filename>.json`, which the container already sees through its `./data` mount. `--render` keeps the old `out.mp4` burn-in for debugging. JSON only is the default.

**Near-player stitching** (in `track.py`):
1. Seed with the track that has the biggest summed box area (today's rule).
2. When that id ends, continue with the first new id that starts within 0.5 s of the gap and whose box centre is within one box-width of the last box.
3. Otherwise leave a gap.
4. *Added during implementation:* edited footage cuts between shots, and the player reappears elsewhere 1–2 frames later, so step 2 rightly refuses to link across the cut. When a chain stops, the biggest track left that shares no frame with the chosen ones seeds a new chain, if its mean box height is at least half the first seed's. The far player and ball kids are much smaller. On the Indian Wells clip this raised coverage from 25% (one shot) to 77% (four shots). The remaining frames are a final wide shot where nobody is that big, so it stays a gap.

The JSON lists the frames where the id changed, so a wrong jump can be found.

**File contract** (version 1). It is the interface between the two branches, so both build against it:

```json
{
  "version": 1, "video": "clip.mp4", "fps": 23.976, "frames": 1199, "width": 1920, "height": 1080,
  "keypoints": ["nose", "l_eye", "…", "r_ankle"],
  "skeleton": [[5, 7], [7, 9], "…"],
  "params": {"model": "yolo26m-pose.pt", "ultralytics": "8.4.244", "tracker": "botsort.yaml",
             "conf": 0.5, "max_gap_s": 0.25, "window_s": 0.15, "polyorder": 2, "commit": "abc1234"},
  "id_switches": [412, 803],
  "raw":    [[[x, y, c], null, "…"], "…"],
  "smooth": [[[x, y], null, "…"], "…"]
}
```

- `raw` and `smooth` have one entry per decoded frame, indexed by frame.
- Each frame holds 17 points, in source pixels. `null` means a joint that wasn't seen or was below `conf`.

**API.** `GET /api/videos/{id}/pose` returns the file (`FileResponse`), or 404 with `"no pose yet: make pose VIDEO=…"`. It needs no new table: the file's presence is the state.

**Overlay** (in `label.js`):
- A `<canvas>` sits in `#overlay`. It is already sized to the picture, not the letterboxed `<video>`.
- On each presented frame (`requestVideoFrameCallback`, the same hook as the stroke badge), compute `i = round(mediaTime*fps)` (`mediaTime` is the presented frame's timestamp, ≈ i/fps) and draw `smooth[i]`, with a dot on every tracked joint. Scale by `canvas.width / pose.width` per axis.
- Colours match `track.py`: left side blue, right side orange, head white, each colour paired with the side's label in the legend.
- Checkboxes: "Skeleton" (on by default) and "Raw points" (small dots, off). Both are kept in `localStorage`, like "Overlay".
- When the file is missing, the page shows the `make pose` hint under the video.
- When `frames`/`fps` disagree with the video's metadata in the DB, the page shows a warning and still draws.

## Alternatives considered

- **Pose in the browser** (MediaPipe / TF.js): live, with no files to manage. But it gives a different model from the CV pipeline, weaker results on small, blurred players, and no zero-lag smoothing. The portfolio point is the Python pipeline.
- **Burned-in `out.mp4`** (today): exact, but there's a second video per clip, no toggles, and the strokes overlay ends up on a different video.
- **Keypoints in SQLite:** about 20 k rows per minute of video, written once and read whole. That's file-shaped data. The DB can point at runs later if there are several runs per video.
- **Interpolating between frames:** no need. `requestVideoFrameCallback` reports the frame actually presented.

## Risks and open questions

- **"Exact position" is the model's estimate.** At contact the wrist blurs, and Savitzky-Golay can trim the peak. The "Raw points" toggle shows the difference. Real accuracy (PCK per joint) is phase 5.
- **Frame alignment.** If the decoder and the browser disagree on frame count (variable frame rate, edit lists), the skeleton drifts. The `frames`/`fps` check catches it. The Djokovic clip is constant 23.976 fps.
- **Stitching can jump to the wrong person** (a ball kid near the baseline). The size and distance gates, plus `id_switches` in the file, make it visible. Proposal: accept it now and tighten it if it shows up.
- **Copyright.** PR evidence uses numbers and the synthetic test clip. Screenshots of the broadcast clip stay local.
- Open question: should Home show a "pose ✓" column? (Proposal: no, because it's out of TLD-0005's scope; add it with the next Home change.)

## Acceptance criteria

- [x] `make pose VIDEO=data/<clip>` writes `data/poses/<clip>.json` matching contract v1. `frames` equals the decoder's frame count, and `params` is filled in.
- [x] `test_track.py` checks:
  - stitching bridges a synthetic id switch, and rejects a far-away id;
  - smoothing keeps a synthetic wrist peak within 5 px;
  - JSON keys and shapes match the contract.
- [x] `test_api.py`: pose returns 200 with the file, and 404 with the hint when there is none.
- [ ] On the Labelling page, frame-stepping (`,` `.`) through one forehand, one backhand and one serve of the Djokovic clip shows the skeleton on the body at the contact frame, with no one-frame lag. This is the owner's manual check, noted in the PR without screenshots.
- [x] The "Skeleton" and "Raw points" toggles work and survive reload. A missing pose file shows the hint, and the page has no console errors (the browser logs the hint's `404` as a network line, which is expected).
- [x] Coverage per joint and the number of id switches on the Djokovic clip are printed by `make pose` and recorded in the PR (numbers only).
- [ ] CI is green: test, api, web. CI does not run pose, since it has no GPU or weights.

## Rollout and rollback

This change is additive:
- Pose files live in local, gitignored `data/poses/`.
- Without a pose file the page behaves exactly as today.
- Rollback: revert the PRs, and `data/poses/` can be deleted freely.

## Tasks

- [x] **A: `pose-extract`.** In `track.py`: stitching, contract v1 JSON (`--render` optional), and `params`. Add `make pose`, and tests in `test_track.py`. Update `docs/architecture.md` (pipeline section). Theory note: `docs/theory/computer-vision/multi-object-tracking.md` (stitching and id switches).
- [x] **B: `pose-overlay`.** The `GET /api/videos/{id}/pose` route plus tests, the canvas skeleton and toggles in `label.js`/`label.html`/`style.css`, browser checks against a synthetic fixture (run locally; CI has no browser), and docs (API table, UI section). Theory note: `docs/theory/ui/canvas-video-sync.md`.
- A and B run **in parallel** (separate worktrees and branches, disjoint files, the shared contract above). A stacks on `pages`, and B stacks on A.
- Then the senior-engineer gate on each, and two PRs.

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| Stitching, frame indexing, smoothing, contract | `cv-engineer` | agent A / `pose-extract` |
| `params` record, model pin, coverage report | `mlops` | agent A / `pose-extract` |
| `make pose` target | `devops` | agent A / `pose-extract` |
| Pose route and tests | `cv-engineer` (contract, frame check) | agent B / `pose-overlay` |
| Canvas skeleton, toggles, hint, legend | `ui-ux-designer` + `cv-engineer` (coordinate scaling, frame sync) | agent B / `pose-overlay` |
| Theory notes | `mentor` | A and B |
| Review before each PR | `senior-engineer` | — |
