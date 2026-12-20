# TLD-0035: One person across changeovers (phase 7, part 2)

**Status:** Approved · step 1 implemented · **Date:** 2026-12-20 · **PR:** [#81](https://github.com/LucasNobrega/Ricardovsky/pull/81) · **Issue:** #43

## Goal
Since TLD-0019 the near track is whoever stands on the near half. Players change ends every odd game, so in a match the near track is the opponent for half the games, and their strokes land in the player's stroke sets. Phase 7's exit: both players tracked on a match video, with each person's identity kept across every changeover.

## Design
**Step 1, who is who (this PR).** The pose step already splits each track into segments, cut at its id switches: a segment is one tracker id, between cuts. Each segment gets an appearance, and the segments are sorted into two people.
- **Appearance.** Up to 6 frames per segment, evenly spread over the frames where the shoulders and hips are seen. Each frame gives two HSV colour histograms: the shirt (shoulders to hips) and the shorts (hips to knees). The segment's appearance is their mean. Colour is what tells two players apart on a broadcast, and it costs no model: a seek and a crop.
- **Two people.** At any moment the near and the far track are different people. So a near segment and a far segment that overlap in time are linked, and each connected group has only two choices: its near segments are person 0 and its far ones person 1, or the other way round. The group takes the choice whose appearances are closest to the two people's mean colours, weighted by frames. The means are then recomputed, and this repeats until nothing changes (at most 10 rounds). The start: the longest near segment is person 0, and the longest far segment overlapping it is person 1.
- Person 0 is whoever is on the near half in the first near segment.
- **Contract v1, a new key per track:** `people: [[first_frame, last_frame, person], ...]`, one entry per segment. A reader that ignores it is unchanged. It is written only when both players were tracked.

**Step 2, the player (next PR).** Details gets "The player is person 0 / 1" (`videos.player_person`). The Strokes step then keeps only the near-track strokes made by that person. The overlay shows each skeleton's person.

## Out
- A re-identification network: colour first, and a network only if colour fails on real footage.
- Strokes made on the far half: the far pose is too small to read.

## Evidence plan
- Synthetic tracks: a changeover is followed; a segment whose colour is ambiguous is decided by the near/far link.
- Ferrer US Open (practice, no changeover): every near segment is the same person, with no false swap.
- A match video with changeovers, once the owner adds one: identity right in every game.

## Acceptance criteria
- [x] `tests.test_people`: a changeover and an ambiguous segment
- [x] Ferrer: all near segments one person, all far ones the other
- [ ] a match video: right in every game (waits for the video)

## Results (step 1)
On Ferrer US Open (9 min of practice: 4 near segments, 36 far):

| Test | Result |
|---|---|
| As filmed (no changeover) | near all person 0, far all person 1 |
| A simulated changeover: the tracks swapped for minutes 4–6, so the real pixels sit on the other half | **0 of 24,716 frames** on the wrong person; the near half is person 1 for 22% of its frames (2 of 9 min) |
| Colour alone, each segment to the nearer mean look | 6 of 40 segments wrong; the near/far link fixes them |
| Time | 73 s for the 9 min video (seeks and crops; pose takes hours) |

Both players wear white shirts here, so colour alone is weak, and the link carries it. A match video will show whether the link is enough when one player is off screen.
