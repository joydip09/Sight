# Sight development log

The [roadmap](../TODO.md) tracks the plan. Each report records what actually shipped and how it was checked. Keep user-facing instructions in the [README](../README.md).

| Phase | Report | Scope |
| --- | --- | --- |
| 01 | [Foundation](phase-01-foundation.md) | Scene records, module scheduling, monitor profile, diagnostics and baseline |
| 02 | [AIR](phase-02-air.md) | Hand landmarks, gesture selection, drawing, two-hand scaling and mirror geometry |
| 03 | [OMNI + SPECTRE](phase-03-omni-spectre.md) | Object search, example prompts, session tracking, labels and vision effects |
| 04 | [DEPTH + AR + GHOST](phase-04-spatial.md) | Experimental relative depth, landmarks, tracked notes and a local 3D scene |
| 05 | [SENTINEL + MEMORY](phase-05-sentinel-memory.md) | In progress: opt-in local event timeline |

## Adding a phase

Create `phase-NN-name.md` when work starts, then add a row here. Record:

1. **Goal and exit check:** the user-visible outcome and how to test it.
2. **Changes:** code paths, controls, configuration compatibility and privacy defaults.
3. **Dependencies:** models, sources, licenses, disk and hardware requirements, and fallbacks.
4. **Evidence:** commands, input, environment and before/after measurements. Separate synthetic replay, hardware checks and labelled accuracy tests.
5. **Limitations:** failures, fixes, deferred work and the next reproducible check.

Update the roadmap only for verified items. Do not include personal captures, machine secrets or local logs in reports.
