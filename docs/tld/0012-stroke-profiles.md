# TLD-0012: Stroke profiles (several stroke sets per video)

**Status:** Draft · **Date:** 2026-12-18 · **PR:** —

## Goal

A video gets **many stroke profiles**, one to many. A profile is one complete set of strokes for the video: the owner's hand labels, or one automatic run of stroke spotting ([TLD-0010](0010-automatic-stroke-classification.md)) with its params. The owner can:
- keep several runs side by side instead of overwriting;
- compare two profiles: the hand labels against a run, or two runs;
- mark one profile per video as the **best**, the one the rest of the app uses.

Phase: 4 (web app) on top of the stroke-recognition work of TLD-0010.

## Scope

**In:**
- Migration 4: a `stroke_profiles` table; `strokes` belong to a profile instead of a video.
- API for profiles (list, create, rename, delete, set best); the stroke endpoints move under a profile.
- A `strokes` pipeline step: the worker runs stage 1 on the pose file and writes a **new** auto profile.
- Labelling page: pick the profile to view and edit, manage profiles, and compare with a second profile.
- `make eval-strokes` scores any two profiles.

**Out:**
- Merging profiles, or accepting single auto strokes into a manual profile (copy a profile is the cheap version, below).
- Per-stroke confidence in the UI (the `score` from `detect()` is stored, not shown).
- Comparing more than two profiles at once.

## Design

```mermaid
erDiagram
    videos ||--o{ stroke_profiles : "has"
    stroke_profiles ||--o{ strokes : "contains"
    stroke_profiles {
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
        int profile_id FK "ON DELETE CASCADE"
        text type
        real start_s
        real end_s
        real contact_s
        real score "auto only"
        text notes
        text created_at
    }
```

**Migration 4** (`shared/schema-4-stroke-profiles.sql`, one transaction like migration 3):
- `stroke_profiles` as above. `UNIQUE (video_id, name)`; `CHECK (source IN ('manual', 'auto'))`; `CHECK ((source = 'auto') = (params IS NOT NULL))`.
- One best per video: partial unique index `one_best_profile ON stroke_profiles (video_id) WHERE is_best`.
- Every video with strokes gets a profile `Manual`, `source = 'manual'`, `is_best = 1`, and its strokes move into it.
- `strokes` is rebuilt (SQLite can't change a foreign key): `video_id` becomes `profile_id`, `score REAL` is added, ids and rows are kept. Index `strokes_profile_start (profile_id, start_s)`.
- `jobs` is rebuilt for its `CHECK`: `step IN ('pose', 'strokes')`. Nothing references `jobs`, rows and the partial index are kept.
- The worker's `SCHEMA_VERSION` becomes 4.

**Best profile.**
- Setting best is one transaction: clear the video's old best, set the new one.
- Deleting the best profile leaves the video with none; the page then asks the owner to pick one.
- A video's first manual profile is created best, so labelling a fresh video works as today.
- "Best" drives: Home's totals and the `stroke_count` column, the Labelling page's default profile, and the default truth of `make eval-strokes`.

**API** (`backend/strokes.py`):

| Method | Path | Does |
|---|---|---|
| GET | `/api/videos/{id}/profiles` | `[{id, name, source, params, is_best, stroke_count, created_at}]` |
| POST | `/api/videos/{id}/profiles` | `{name, copy_from?}` → a new manual profile, empty or a copy of another (so an auto run can be corrected by hand without losing it) |
| PATCH | `/api/profiles/{id}` | `{name?, is_best?}` |
| DELETE | `/api/profiles/{id}` | `204`, its strokes go with it |
| GET / POST | `/api/profiles/{id}/strokes` | as today's `/api/videos/{id}/strokes` |
| PATCH / DELETE | `/api/strokes/{id}` | unchanged |
| GET | `/api/profiles/{a}/compare/{b}` | the TLD-0010 metrics with `a` as truth: matched, missed, extra, timing error, per-class agreement, confusion matrix |

The old `/api/videos/{id}/strokes` goes away; the frontend is the only caller.

**Auto runs.**
- Labelling page, pipeline step 4 *Strokes*: **Run** queues a `strokes` job. It needs the pose file.
- The worker runs `detect(pose, hand, StrokeParams())` and inserts the profile and its strokes in one transaction, named `Auto YYYY-MM-DD HH:MM`, `params` = the `StrokeParams` as JSON. Seconds, so the job is short, but it goes through the queue like pose so the worker stays the only process with numpy and scipy.
- Each run is a new profile; nothing is overwritten. Old runs are deleted by hand.
- Auto profiles are editable like manual ones; `source` records where they came from, not a lock.

**Labelling page.**
- Above the stroke list: a **profile** select (name, `★` on the best, stroke count), and *New*, *Copy*, *Rename*, *Delete*, *Set as best*.
- **Compare with:** a second select. Its strokes draw as a second, thinner lane under the timeline bars, and a line of numbers from the compare endpoint (e.g. `28/33 matched ±0.15 s, 62 ms, 26/28 same type`). Off by default.
- The marks, keys and save flow are unchanged; they write to the selected profile.

**`make eval-strokes`:** truth = each video's best manual profile, prediction = a fresh `detect()` as today. New flags `--truth NAME` and `--pred NAME` score stored profiles by name instead, so two stored runs, or the labels and a stored run, compare without re-running.

## Alternatives considered

| Option | Verdict | Why |
|---|---|---|
| A `profile` text column on `strokes` | no | no place for params, best or per-profile name rules; renaming touches every row |
| `videos.best_profile_id` instead of `is_best` | no | circular foreign key between `videos` and `stroke_profiles`; the partial unique index gives the same rule |
| Auto predictions in a JSON file per run, labels in the DB | no | two code paths to compare and to show on the timeline |
| Run stage 1 in the app | no | the app image has no scipy; the job queue exists already |

## Risks and open questions

- **Name.** "Profile" is the owner's word; it can be confused with a player profile. **Question:** keep "profile", or call it a "stroke set"?
- **What "best" means for evaluation.** If the best profile is an auto run, scoring auto against it is circular. Proposal: `make eval-strokes` uses the best **manual** profile as truth, and skips a video with none.
- **Migration 4 rebuilds two tables.** Back up `data/ricardovsky.db` first; the test runs it on a v3 copy.
- The worker and the app must both be on schema 4: the worker refuses to start on an older DB, as today.

## Acceptance criteria

- [ ] Migration 4 on a v3 DB with strokes on two videos: each video has one `Manual` profile, best, holding all its strokes with their ids; `foreign_key_check` and `integrity_check` pass; old jobs are kept.
- [ ] The DB refuses two best profiles for one video, two profiles with one name on a video, and an auto profile without params.
- [ ] API tests: create, copy, rename, set best (the old best is cleared), delete (strokes go with it), strokes under a profile, compare numbers on two small hand-made profiles.
- [ ] Worker test: a `strokes` job on a synthetic pose file creates a new auto profile with params and strokes; a second run creates another.
- [ ] Labelling page (checked once in the browser): switch profiles, create, copy, rename, delete, set best; the compare lane and its numbers.
- [ ] Home counts the best profiles only.
- [ ] `docs/architecture.md`: ER diagram, API table, pipeline steps. CI green.

## Rollout and rollback

Back up `data/ricardovsky.db`, then deploy; the app migrates at start, then restart `make worker`. Rollback: revert the PR and restore the backup (migrations are forward-only).

## Tasks

- [ ] A: migration 4 + DB tests.
- [ ] B: profile API, strokes under profiles, compare endpoint (move `match`/metrics off scipy so the app can import them).
- [ ] C: `strokes` worker step + test; `eval-strokes` flags.
- [ ] D: Labelling page profile bar and compare lane; Home totals.
- [ ] E: docs, senior-engineer review, PR.

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| A | `db-designer` + `db-manager` | inline / `profiles` |
| B, C | `db-manager` + `mlops` | inline / `profiles` |
| D | `ui-ux-designer` | inline / `profiles` |
| E | `senior-engineer` | inline / `profiles` |
