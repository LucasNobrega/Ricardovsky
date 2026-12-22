# TLD-0039: Stroke review queue

**Status:** Implemented · **Date:** 2026-12-23 · **PR:** [#138](https://github.com/LucasNobrega/Ricardovsky/pull/138)

## Goal
Review where the stroke detector and the labels disagree, one short clip at a time, with one key per answer. Each answer corrects the labels, so scores become truer and training data better. Today this means comparing two stroke sets on the Strokes page by eye.

The queue on the current labels has about 850 cards: 444 extra detections, 258 missed strokes, 27 strokes timed differently and 120 with a different type. This leaves out the Djokovic–Kecmanović video, whose pose file is blank.

## Scope
**In:** a Review page, a command that finds the disagreements, a table of answers.
**Out:** drawing new strokes from nothing (the Strokes page does that), retraining, racket labels.

## Design
```text
make check-strokes            4 models, each video read by the one that never trained on it
  -> an automatic stroke set per video, "Held-out check <date>"
GET  /api/review              compares it with the manual set -> cards, minus those answered
/review                       plays one card, takes one key
POST /api/review/answers      changes the manual set and stores the answer, in one transaction
DELETE /api/review/answers/N  undo: restores the label as it was
```

**The page.** The clip loops from 0.7 s before the stroke to 0.7 s after it, at half speed, with the skeleton on. Beside it: the question, the detector's type and the label's type. Below it: the timeline with both strokes.

| Card | Question | Enter | X |
|---|---|---|---|
| Extra | Is this a forehand? | Add it to the labels | Not a stroke |
| Missed | Is this label right? | Keep it | Delete the label |
| Type | Which type is it? | Take the detector's type | Keep the label's type |
| Timing | Which timing is right? | Take the detector's timing | Keep the label's timing |

- `1`–`9` answers with another stroke type. `Q` `W` `E` move the start, contact and end to the frame shown. `S` skips, `Z` undoes, `Space` pauses. These match the Strokes page.
- The next card loads by itself. Filters: kind of card, video. Order: extra detections first, highest detector score first, since those are the likeliest missing labels.
- A counter shows cards answered and left, and how many extras turned out to be real strokes.

**Why held-out models.** The active model trained on these labels, so it has learned to repeat their mistakes. A model that never saw the video has not.

**Table (migration 12), `stroke_reviews`:** video, kind, start, contact, end, answer, the label before and after as JSON, time. An answer belongs to a moment in the video, not to a stroke set. A later check therefore does not ask again about a stroke that overlaps an answered one of the same kind.

**Final test.** With a frozen split, final-test videos never enter the queue, as on the Analytics page.

## Alternatives considered
- **A mode of the Strokes page:** it already holds editing, live labelling, sets, court and pipeline. One question at a time needs an empty page. The player, skeleton and type keys are reused.
- **The active model's detections:** no training needed, but they hide the errors we want to find.
- **Deleting rejected detections from the automatic set:** no new table, but the next check would ask again, and "the label is right" has nowhere to go.

## Risks and open questions
- Answers change training labels. Each one stores the label before it, so any can be undone later.
- Accepting the detector's timing can copy its bias. The clip shows the contact frame, and `W` corrects it.
- `make check-strokes` trains four models on the CPU. In the last evaluation that took about 10 minutes, with all four at once.

## Acceptance criteria
- [x] Each of the four cards, answered both ways, leaves the expected manual set (API test, temporary DB).
- [x] Undo restores the label exactly.
- [x] An answered card stays away after a new check.
- [x] No final-test video appears when a split is frozen.
- [x] A card can be answered with the keyboard alone (browser test, synthetic clip). CI is green.

## Rollout and rollback
Migration 12 only adds a table. Reverting the code leaves the corrected labels in place.

## Tasks
- [x] `stroke_reviews`, the comparison and the API, with tests
- [x] `make check-strokes`
- [x] The Review page, its browser test, docs

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Table, API | `db-designer`, `db-manager` | inline, `feat/stroke-review-queue` |
| Page | `ui-ux-designer` | inline, same branch |
