# TLD-0032: Every algorithm kept and selectable

**Status:** Implemented · **Date:** 2026-12-20 · **PR:** #62

## Goal
Architecture, for every phase: no algorithm is thrown away. Each one stays registered, and the toml picks it, so any alternative can be run, compared or brought back by changing one line. The owner asked for this on 2026-12-20: "Never throw away anything… in case we want to compare or go back to a previous solution."

[TLD-0015](0015-object-oriented-structure.md) already has a registry: each role (`[racket] tracker`, `[strokes] spotter`, …) names one registered implementation. The gaps:
1. **Switching breaks the start.** With `held`'s parameters in the file, `[racket] tracker = "interp"` stops the worker with "unknown setting racket.smooth": flat keys are checked against the *selected* implementations only.
2. **Two alternatives can't keep different values of the same key** (`held` and `interp` both have `max_gap_s`).
3. **Not every output says what made it.** Stroke sets record their spotter's parameters, but not its name.

## Scope
**In:**
- Flat keys checked against every registered implementation of the section's roles.
- An optional table per implementation, `[<section>.<name>]`, every table checked whether it's selected or not.
- Stroke sets recording their spotter.
- Docs, and the example toml.

**Out:**
- Named presets across sections (a "v1" bundle that sets several roles at once). Add them when there are two bundles worth naming.
- New CLI flags: `RICARDOVSKY_<SECTION>_<KEY>` already overrides any setting for one run, e.g. `RICARDOVSKY_RACKET_TRACKER=interp make eval-racket`.

## Design
```toml
[racket]
tracker = "interp"       # registered: held, interp, none
smooth = 0.05            # held's: kept, unused while interp is selected (was: "unknown setting")
max_gap_s = 0.3          # shared: every selected implementation with this field takes it

[racket.interp]          # optional: interp's own values, over [racket]'s
max_gap_s = 0.5
```
`App.engines(section)`:
- **Flat keys are shared,** as before: each selected implementation takes the ones that are its fields. Many roles share one Params class (pose's estimator, stitcher and smoother; ball's picker, tracker and events), so per-implementation tables for everything would repeat each key three times.
- **A flat key is an error only if no registered implementation of the section has it.** A typo still stops the start; a parameter of an unselected alternative doesn't.
- **`[section.<name>]` is one implementation's own,** over the file's flat keys. The env (`RICARDOVSKY_<SECTION>_<KEY>`) and the CLI's overrides win over both.
- **Every table is checked, selected or not:** its name must be a registered implementation of the section, and its keys that implementation's fields.

Outputs say what made them:
- **Already recorded:** the pose file's `params` (with the model) and the objects file's (with `racket_tracker`).
- **Added:** stroke sets get `spotter` in their `params`.

**Practice, recorded in the architecture doc:** a replacement algorithm is a new registered class next to the old one, never an edit in place; the default moves in `config.ENGINES`; the eval commands score any of them.

## Alternatives considered
- **A table per implementation for every parameter:** this was the first draft. It repeats the shared Params, and the owner's flat toml would need moving.
- **Flat keys prefixed by role (`tracker_smooth`):** long names, and still no second value per alternative.
- **One toml per algorithm:** the settings scattered across files.

## Risks and open questions
- **A key shared by two implementations with different meanings** still reads one value unless a table separates them. None today; the table is the escape hatch.
- **Old algorithms edited in place before this rule** (e.g. the ball picker before #58) aren't recoverable by name. Where it mattered, their behaviour is still reachable through parameters.

## Acceptance criteria
- [x] `test_switching_an_implementation_keeps_the_others_settings`:
  - with `held`'s `smooth` in the file, `interp` builds;
  - `[racket.interp] max_gap_s` beats the flat one, and the env beats the table;
  - `held` still gets its flat and table values;
  - a typo flat key errors;
  - an unselected table's typo errors;
  - an unknown table name errors.
- [x] `test_engines_from_settings`: the example toml still lists every default's parameters and builds with its `[racket.interp]` table.
- [x] The owner's toml builds every section unchanged.
- [x] A stroke set's `params` names its spotter (`test_worker`).
- [x] Docs: `docs/architecture.md` (Strategies), `README.md` (Settings), the example toml's header.

## Rollout and rollback
Existing tomls load as before. Rollback is a revert.

## Tasks
- [x] `App.engines`: shared flat keys over every registered implementation, tables, precedence, checks, with the test.
- [x] Stroke sets' spotter; the example toml; docs.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Settings and registry | `devops` | inline, `engine-tables` |
