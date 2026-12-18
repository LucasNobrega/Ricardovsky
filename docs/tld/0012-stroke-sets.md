# TLD-0012: Stroke sets (several per video)

**Status:** Implemented · **Date:** 2026-12-18 · **PR:** #14

## Goal

A video gets **many stroke sets**, one to many. A stroke set is one complete set of strokes for the video: the owner's hand labels, or one automatic run of stroke spotting ([TLD-0010](0010-automatic-stroke-classification.md)) with its params. The owner can:
- keep several runs side by side instead of overwriting;
- compare two sets: the hand labels against a run, or two runs;
- mark one set per video as the **best**, the one the rest of the app uses.

Phase: 4 (web app) on top of the stroke-recognition work of TLD-0010.

## Scope

**In:**
- Migration 4: a `stroke_sets` table; `strokes` belong to a set instead of a video. **No current data is lost:** every stroke moves, with its id, into a `Manual` set of its video.
- API for stroke sets (list, create, copy, rename, delete, set best); the stroke endpoints move under a set.
- A `strokes` pipeline step: the worker runs stage 1 on the pose file and writes a **new** auto set.
- Labelling page: pick the set to view and edit, manage sets, and compare with a second set.
- `make eval-strokes` scores against the best manual set.

**Out:**
- Merging sets, or accepting single auto strokes into a manual set (copying a set is the cheap version).
- Per-stroke confidence in the UI (the `score` from `detect()` is stored, not shown).
- Comparing more than two sets at once.

## Design

```mermaid
erDiagram
    videos ||--o{ stroke_sets : "has"
    stroke_sets ||--o{ strokes : "contains"
    stroke_sets {
        int id PK
        int video_id FK "ON DELETE CASCADE"
        text name "UNIQUE per video"
        text source "manual | auto"
        text params "JSON StrokeParams, auto only"
        int is_best "0/1, at most one per video"
        text created_at
    }
    strokes {
        int id PK
        int set_id FK "ON DELETE CASCADE"
        text type
        real start_s
        real end_s
        real contact_s
        real score "auto only"
        text notes
        text created_at
    }
```

**Migration 4** (`shared/schema-4-stroke-sets.sql`, one transaction like migration 3, so a failure leaves the DB at v3):
- `stroke_sets` as above. `UNIQUE (video_id, name)`; `CHECK (source IN ('manual', 'auto'))`; `CHECK ((source = 'auto') = (params IS NOT NULL))`; a name can't be blank.
- One best per video: partial unique index `one_best_set ON stroke_sets (video_id) WHERE is_best`.
- **Data:** every video with strokes gets a set `Manual`, `source = 'manual'`, `is_best = 1`. `strokes` is rebuilt (SQLite can't change a foreign key): `video_id` becomes `set_id`, `score REAL` is added, and every row is copied into its video's `Manual` set with its id, type, times, notes and `created_at`. Index `strokes_set_start (set_id, start_s)`.
- `jobs` is rebuilt for its `CHECK`: `step IN ('pose', 'strokes')`. Every row and the partial index `one_active_job` are kept.
- The worker's `SCHEMA_VERSION` becomes 4.

**Best set.**
- Setting best is one transaction: clear the video's old best, set the new one.
- A new manual set is created best when the video has no best set, so labelling a fresh video works as today. Auto runs are never made best on their own.
- Deleting the best set leaves the video with none until the owner picks one.
- "Best" drives Home's totals and the videos' `stroke_count`, and the Labelling page's default set.

**API** (`backend/strokes.py`):

| Method | Path | Does |
|---|---|---|
| GET | `/api/videos/{id}/stroke-sets` | `[{id, video_id, name, source, params, is_best, stroke_count, created_at}]`, newest first |
| POST | `/api/videos/{id}/stroke-sets` | `{name, copy_from?}` → a new manual set, empty or a copy of another set of the video (so an auto run can be corrected by hand and still kept) |
| PATCH | `/api/stroke-sets/{id}` | `{name?, is_best?}` |
| DELETE | `/api/stroke-sets/{id}` | `204`, its strokes go with it |
| GET / POST | `/api/stroke-sets/{id}/strokes` | as today's `/api/videos/{id}/strokes` |
| PATCH / DELETE | `/api/strokes/{id}` | unchanged |

`GET /api/videos` gains `best_set_id`. The old `/api/videos/{id}/strokes` goes away; the frontend is the only caller.

**Auto runs.**
- Labelling page, pipeline step 4 *Strokes*: **Add analysis** queues a `strokes` job. It needs the pose file.
- The worker runs `detect(pose, hand, StrokeParams())` and inserts the set and its strokes in one transaction, named `Auto YYYY-MM-DD HH:MM:SS`, `params` = the `StrokeParams` as JSON. It takes seconds, but it goes through the queue like pose, so the worker stays the only process with numpy and scipy.
- Each run is a new set; nothing is overwritten. Old runs are deleted by hand.
- Auto sets are editable like manual ones; `source` records where they came from, not a lock.

**Labelling page.**
- Above the stroke form: a **stroke set** select (name, `★` on the best, stroke count) with *New*, *Copy*, *Rename*, *Set as best* and *Delete*. Names are typed in an inline form under the buttons.
- **Compare with:** a second select. Its strokes draw as a second, thinner lane under the timeline bars, with one line of numbers, the viewed set taken as truth: contacts matched one to one at ±0.15 s (the TLD-0010 rule, nearest first), mean timing error, extra contacts, and how many matched pairs have the same class (volleys and overhead count as Unknown). Computed in the page: both sets are loaded there already, and the app image has no `engines/`.
- The marks, keys and save flow are unchanged; they write to the selected set. Saving on a video with no set creates `Manual` first.

**`make eval-strokes`:** truth = the video's best set if it is manual, else its newest manual set. A video with no manual set, or an empty one, is not evaluated. The prediction is a fresh `detect()` as today.

## Alternatives considered

| Option | Verdict | Why |
|---|---|---|
| A `set` text column on `strokes` | no | no place for params, best or name rules; a rename touches every row |
| `videos.best_set_id` instead of `is_best` | no | circular foreign key between `videos` and `stroke_sets`; the partial unique index gives the same rule |
| Auto predictions in a JSON file per run, labels in the DB | no | two code paths to compare and to draw on the timeline |
| Run stage 1 in the app | no | the app image has no scipy; the job queue exists already |
| A compare endpoint | no | the scoring lives in `engines/`, which the app image doesn't ship; the page has both sets |

## Risks and open questions

- **Migration 4 rebuilds two tables.** Back up `data/ricardovsky.db` first. The test runs it on a v3 DB and checks every stroke and job survives.
- The worker and the app must both be on schema 4: the worker refuses to start on an older DB, as today.

## Acceptance criteria

- [x] Migration 4 on a v3 DB with strokes on two videos and a job: each video has one `Manual` best set holding all its strokes with their ids and fields; the job is kept; `foreign_key_check` and `integrity_check` pass.
- [x] The DB refuses two best sets for one video, two sets with one name on a video, and an auto set without params.
- [x] API tests: create (the first is best), copy, rename, set best (the old best is cleared), delete (strokes go with it), strokes under a set, `stroke_count` and `best_set_id` on the video.
- [x] Worker test: a `strokes` job on a synthetic pose file creates an auto set with params and strokes; a second run creates another.
- [x] Labelling page (checked once in the browser): switch sets, create, copy, rename, set best, delete; the compare lane and its numbers; step 4 runs.
- [x] `docs/architecture.md`: ER diagram, API table, pipeline steps.
- [ ] CI green (on the PR).

## Rollout and rollback

Back up `data/ricardovsky.db`, then deploy; the app migrates at start, then restart `make worker`. Rollback: revert the PR and restore the backup (migrations are forward-only).

## Tasks

- [x] A: migration 4 + migration test.
- [x] B: stroke-set API, strokes under sets, videos' `best_set_id`.
- [x] C: `strokes` worker step + test; `eval-strokes` truth set.
- [x] D: Labelling page set bar, compare lane, step 4; Home totals.
- [x] E: docs, senior-engineer review, PR.

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| A | `db-designer` + `db-manager` | inline / `stroke-sets` |
| B, C | `db-manager` + `mlops` | inline / `stroke-sets` |
| D | `ui-ux-designer` | inline / `stroke-sets` |
| E | `senior-engineer` | inline / `stroke-sets` |
