# TLD-0038 · Data science dashboard

21 December 2026 · [Operator guide](../guide.md#analytics) · [PR #90](https://github.com/LucasNobrega/Ricardovsky/pull/90)

## Decisions the page supports

- Which recordings lack player details or timed labels?
- Which stroke types and camera views are underrepresented in training?
- Did the selected experiment improve on its reference when both used the same holdout and scoring rules?
- Which classes does the spotter confuse when it finds the correct contact?

## Data contract

The [analytics endpoint](../../src/ricardovsky/api/analytics.py) builds a read-only snapshot when the page opens or the user presses Refresh. SQLite groups manual strokes by video and type. The response includes counts and recording metadata, omitting notes, pose data, checkpoint contents, model paths and training errors. The page filters these summaries locally. It does not submit jobs or fetch the video library endpoint, which scans for new files.

| Measure | Denominator and exclusions |
|---|---|
| Videos labelled | Recordings with at least one stroke in the preferred manual set, divided by selected recordings. An empty reviewed negative is valid. |
| Stroke share | Manual labels of that type divided by all manual labels in scope. Includes manual labels outside reviewed ranges. Automatic sets do not count. |
| Timed contacts | Labels with contact time divided by all manual labels. Live intervals still support event detection. |
| Recording diversity | The selected videos, including unspecified metadata. The named-player count uses distinct database player IDs. The frozen split counts all declared participants instead. |
| Reviewed duration | Sum of explicit intervals in the frozen split, or staged review intervals in exploratory mode. Staged intervals only affect scoring after freeze. An unknown duration is different from zero. |
| Racket frames | Completed frame annotations, including reviewed negatives. Skipped frames do not count. |

Selection follows the same manual-set rule as stroke training. Prefer the best manual set, otherwise the newest manual set. Home may display a different total because its best set may be automatic.

## Protecting the split

With a [frozen assignment](0037-evaluation-integrity.md) only training and validation recordings appear in the review table and charts. The full split summary exposes the final partition's size, participant count and reviewed duration. Neither final-test filenames nor their label distribution appear. Recommendations use the training selection only. Missing metadata, unknown stroke types and underrepresented model classes are prompts to inspect footage. They provide no automatic assessment of label correctness.

Without a split, the library is exploratory. A draft or an invalid frozen file blocks the snapshot until resolved. The dashboard never falls back to the whole library on a verification error.

## Experiment comparison

Inspect the 50 newest stroke manifests, retaining runs for the current split. A fingerprint of the held-out inputs, protocol and split controls whether differences are displayed. Training accuracy is descriptive. Frame F1 includes the background class. A missing score is shown as a dash. Event metrics use the disjoint prediction assignment in TLD-0037.

New holdout runs persist pooled and per-recording scores. The timed matrix counts matched contacts within ±150 ms. The combined matrix adds predictions inside live intervals after timed matching. Both exclude misses and extra predictions. These appear in the error table next to the number of matched events with incorrect types. Only recordings listed in the run’s holdout and visible in the current library can appear. For historical runs the API also recognises the fixed six-class table and numeric timed and live rows in the first 128 KiB of a saved Markdown report. Missing or incomplete tables stay unavailable. No reevaluation happens in the browser.

## Checks

[API tests](../../tests/test_analytics.py) use a temporary SQLite database and synthetic manifests. [Browser tests](../../tests/analytics_browser.py) check navigation, filtering, pagination, missing results, comparison eligibility and mobile overflow on a GitHub-hosted runner. Preview screenshots use synthetic examples.
