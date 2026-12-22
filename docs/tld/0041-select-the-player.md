# TLD-0041: Select the player to track

**Status:** Implemented · **Date:** 2026-12-23 · **PR:** [#145](https://github.com/LucasNobrega/Ricardovsky/pull/145) · **Issue:** [#112](https://github.com/LucasNobrega/Ricardovsky/issues/112)

## Goal
Body pose follows the largest person unless the owner picks one ([TLD-0023](0023-pick-the-player.md)). The pick exists, but it is hard to use: two plain buttons under the timeline, nobody highlighted, no sign of who is selected, and no way to undo one wrong click. In the DB, one video has three clicks on frame 0, probably attempts to correct the first one. This ticket makes the choice visible.

## What already works
- Picks are stored with the video and survive a reload.
- A pick overrides size. Where the picked person is lost, the track has a gap: nobody larger takes over.
- Since the `baseline` pipeline, the pose file lists every person detected in each measured frame (`detections`). The page only drew them under "Raw detections".

## Design
All on the Strokes page. No change to the DB, the API or the worker.
- **Select player**, a button on the picture, with **Select far player** beside it. It pauses the video and draws a box with a letter around every person detected in that frame.
- **Choosing:** click a person, or use the buttons A, B, C under the picture (keyboard). `Esc` cancels. The page finds the person under a click with the worker's own rule, so what is highlighted is what the worker will seed. A click on nobody is refused.
- **Several selections:** one per camera shot, as before. A new one on the same frame replaces the old one. On another frame it is added, unless "Another player: drop the earlier selections" is ticked.
- **Who is selected:** the picture says whether tracking is automatic or follows a selection. The line under it lists each selection, with a button to go to its frame, where the person is boxed, and one to remove it. After Body pose, the skeleton carries the tag "Selected".
- **Back to automatic** clears the selections.
- **What to run:** the page compares the selections with those the pose file was made from (`params.picks`). When they differ it says so, and names the steps to run again: Body pose, Ball and racket, Strokes.
- **When to select again:** once the file follows the selection, the page counts the stretches of 1 s or more without the player and offers **Go to next gap**.

## What the page cannot do
- **Highlight without a pose file.** The web app runs no network. A video never tracked, or tracked before the `baseline` pipeline or with `motion`, has no list of people. The page says so, and a click on the picture still works, as today. 33 of the 40 pose files are like this until Body pose runs again.
- **Show the new track at once.** A selection takes effect when Body pose runs again.
- **Tell a cut from an occlusion**, or from the player leaving the picture. All three are a gap.
- **Promise that a highlighted person is tracked.** The boxes come from detection frame by frame; the selection run uses a tracker, which can miss somebody the detector saw, mostly in the first frames after a cut. That shows up as a gap.

## Alternatives considered
- **Detect people when the button is pressed** (a job on the worker): works on every video, but waits behind the queue, and needs a new job step.
- **One button, near or far decided from the court:** a wrong guess would put the player's strokes on the wrong track. The two names match the Players menu.

## Results
A 5 s clip (150 frames, 30 fps) with one player in front and three smaller people beside the court, no court file. The worker's Body pose step ran on the CPU on a temporary copy of the data.

| | Frames followed | Median x | Median height of the body |
|---|---|---|---|
| Automatic | 150 of 150 | 994 px | 277 px |
| One selection, a smaller person at the side | 150 of 150, no id switch | 1650 px | 123 px |

## Acceptance criteria
- [x] a clip with a larger bystander: select the smaller person, run Body pose, and the smaller person is followed
- [x] the selection is shown after a reload
- [x] back to automatic: the stored selection is empty again and the page names the steps to run. Body pose was not run a third time: with no selection its input is that of the first row above
- [x] everything can be done with the keyboard
- [x] `tests/test_people.mjs`: the person under a click, a point on a partly covered person, the gaps
- [ ] a real camera cut or occlusion on a selected player: the gap line was checked with a made-up gap only
