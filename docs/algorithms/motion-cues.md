# Optional cues for a missed swing

These [offline experiments](../../src/ricardovsky/engines/racket/cues.py) implement #121–123. The default tracker remains `held`. Each trial computes a stroke-independent joint fit after removing all racket candidates in its hidden interval. Corrections rotate the estimated head around the fitted dominant wrist only on filled or projected frames. The first pass and original observations stay available.

## Replay one stroke

Run Body pose and optionally Ball first. Choose a training or validation clip with a dominant hand. The example uses a broad development interval in the first shot. Its boundaries are not reviewed phases.

```sh
cat >/tmp/ric-cues.json <<'JSON'
{"stroke":"backhand","start":0,"end":38,"support":true,"contact":true}
JSON
make benchmark-racket VIDEO=Novak-Djokovic_Indian-Wells_2013_backhand_cut.mp4 \
  ARGS="--cues /tmp/ric-cues.json --trial 12-17"
```

Stroke endpoints are inclusive source frames. The mask hides frames 12 through 16. Omit `--trial` for natural misses. Keep the stroke and the mask inside one continuous shot and player segment. Use a classifier or independently supplied interval and family. Never infer them from unmasked racket predictions for the same trial.

The command prints a JSON path under `data/eval/reconstruction/<key>/cues/`. Compare `scores.joint` with `scores.refined` on identical targets. Repeat with one cue enabled at a time. The report records the configuration, training fingerprints, model, ball fingerprint, credited frames and both tracks. `turn_correction_rad` records the second pass. Uncertainty and measured-point provenance come from the first pass.

## Supporting hand

Use `"support":true` with `"stroke":"backhand"`. Both supporting elbow and wrist need raw confidence of at least 0.6. The wrist must project 8–42% along the wrist-to-tip segment within 0.48 rad of its axis for two adjacent frames. A qualifying frame contributes 35% of its angular discrepancy. Separation releases the constraint immediately. Missing observations and other families use the original fit. The measured butt and dominant pivot remain separate pending #110.

`swaps` counts changes in the wrist nearest to the estimated butt on consecutive frames with two confident wrists. Ties within 1 px break the sequence. Null means no comparison was possible. `pivot_changes` counts actual changes to dominant attachment. A proximity swap alone cannot establish a hand change.

## Contact and audio

Use `"contact":true` to check the existing ball track. The experiment ignores filled detections and the stored racket track. It fits incoming and outgoing lines to two or three measured points each, allows a missing central observation, checks flight agreement and a direction change, then tests the extrapolated point against the projected head ellipse. It rejects nearby bounce markers and bounce-like vertical reversals. A candidate may turn an estimated head towards the ball. A missing ball track or insufficient evidence returns null.

One stroke yields at most one candidate. The inclusive ±1 frame window is an image-plane proposal. Depth and impact remain uncertain. For optional audio supply `"audio":{"sync_error_s":0.003,"peaks_s":[0.531]}` with independently synchronised transient times in video seconds. An isolated peak within half a frame or 25 ms, whichever is smaller, refines timing only when the measured clock error is at most half that tolerance. Peaks alone cannot create a hit. Peak extraction is external.

For scoring only, add `"review":{"contact_s":0.53}` for a manually timed impact, or `"review":{"contact_s":null}` for a reviewed miss, practice swing or bounce. Omit review for unknown timing. Compare `contact_error_ms`, `missed_contact` and `false_contact` with audio omitted and included.

## Review phases and train a prior

1. Freeze recording groups using the [dataset workflow](../guide.md#freeze-a-dataset). Keep players, sessions and source footage disjoint. The worker requires training inputs and a validation target before loading any phase examples.
2. Review training footage frame by frame. Mark the inclusive stroke interval and each independently visible phase. Use preparation for the ready movement, backswing for take-back, drop for lowering into the swing, acceleration for the forward drive, contact for the plausible impact interval, follow-through for continued motion and recovery for the return to readiness. Skip uncertain phases. Short and overlapping intervals are allowed. Never divide a stroke into fixed fractions to generate annotations.
3. Verify visible tip labels and the selected arm. Resolve disputed boundaries with a second review. Keep unresolvable phases absent. One-frame annotations remain valid for review but need two distinct supported samples for velocity estimation.
4. Supply the target family, viewpoint and predicted stroke bounds. Add training annotations grouped by library filename, as shown below.

```json
{
  "stroke":"backhand", "view":"side", "start":8, "end":33,
  "training":{
    "training-session.mp4":[
      {"stroke":"backhand","view":"side","start":112,"end":149,
       "phases":[["backswing",113,122],["acceleration",121,136],["follow_through",136,149]]}
    ]
  }
}
```

Each reviewed example stores unwrapped forearm-to-tip angles, angular velocities and phase duration in video seconds. Cubic Hermite interpolation uses those samples at the corresponding normalised time. Two observed anchors must agree within 0.6 rad. Gaps with disagreement above 0.7 rad get no vote. Median votes carry 25% weight within a view and 10% across views. Compare unseen players by family, view and atypical technique. Repeat with incorrect family predictions to measure harm. See [development results](../results.md#optional-motion-cues).
