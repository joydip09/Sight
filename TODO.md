# Sight — Integrated vision roadmap

Build one local workspace where features share a camera, tracked objects and events. Keep the basic monitor usable without optional models. Smoking detection stays available as a module, not the organizing principle of the interface.

**First integrated demo:** point at a tool, pinch to select it, track it after the hand moves away and attach a label. Start with manual ROI selection as a fallback. Later, ask about the selected tool and pin a verified reference beside it.

## Working baseline

- [x] Local OpenCV capture with latest-frame buffering and reconnect handling.
- [x] Face tracking, manual ROI tracking, target cycling and optional smoking cues.
- [x] Browser-rendered overlays, live controls, snapshots, event history and diagnostics.
- [x] CUDA-first smoking inference with CPU fallback at startup.

## Resource limits and experiment rules

Development laptop, December 21, 2026: RTX 4050 Laptop GPU (6,141 MiB VRAM), 15 GiB system RAM, about 32 GiB free on the project filesystem. Sight already occupies about 6.5 GiB. Earlier webcam runs delivered roughly 10–12 FPS at 640 × 480 despite requesting 30 FPS. Recheck before each model trial; these are observations, not guaranteed capacity.

- **Disk:** initially keep at least 15 GiB free. Check weights, dependencies, caches, temporary conversions, datasets and checkpoints before downloading. Reuse the working environment where compatible. Never silently delete existing files to make room.
- **GPU:** initially aim to leave 1 GiB of VRAM free under load. Measure total device usage, including the desktop and browser. Try one heavy model at a time; start small, load on demand and unload idle models. Defer anything that cannot fit safely.
- **Responsiveness:** compare against the same input and lighting. Record capture and processing FPS, median and p95 frame age, dropped frames, peak VRAM/RAM, disk growth and task accuracy. Keep the preview responsive even when a slow job fails. Never trade accuracy for speed without reporting the difference.
- **Privacy:** keep inference local. New memory, microphone, recording and automation features are opt-in. Keep camera data, embeddings, weights and training artifacts out of Git. Test with temporary output directories.

## 1. Foundation

[Phase report and test commands](docs/phase-01-foundation.md) · [Development log](docs/README.md)

- [x] Record a repeatable baseline for capture only, face tracking, ROI and smoking mode. Add a short replay test independent of webcam FPS.
- [x] Define a scene record: frame ID, monotonic timestamp, image dimensions, source module, track IDs, geometry, scores and events. Specify coordinates, expiry and how to handle late results.
- [x] Give modules a common interface for loading, processing, reporting health and releasing resources. Adapt existing detectors first; preserve current configs, thresholds, event behavior and annotated snapshots.
- [x] Add a monitor-first startup profile and independent feature switches. Keep smoking cues selectable without loading their model when disabled. Respect existing saved choices.
- [x] Schedule modules at independent rates with bounded queues, cancellation and a latest-frame policy. Keep slow work off the capture and UI paths.
- [x] Show per-module time, actual inference provider, memory use and fallback reasons. Add camera resolution/FPS selection with requested versus measured values.
- [x] Verify repeated toggles, camera loss, missing weights, CPU-only operation and a 30-minute session without growing queues or stale overlays.

**Exit check:** enable and disable a detector during a live session without restarting the camera or losing the selected ROI. Compare against the baseline before adding more models.

## 2. AIR — hand interaction

[Phase report and manual check](docs/phase-02-air.md)

- [x] Prototype hand landmarks and handedness with MediaPipe. Map camera coordinates to the fitted browser preview, including mirror mode, resize and high-DPI screens.
- [x] Implement pointing, pinch/release and open-palm cancel with smoothing, dwell time and separate activation/release thresholds. Keep mouse controls available.
- [x] Connect pinch selection to CSRT. Verify replayed gestures, false starts, two hands, occlusion and low frame rates. Add experimental air drawing and two-hand scaling.
- [x] Validate live gesture reliability with a person performing the manual checks. Record misses and false activations before tuning thresholds.

## 3. OMNI + SPECTRE — objects and vision modes

[Phase report, comparison and manual checklist](docs/phase-03-omni-spectre.md)

- [x] Trial YOLOE text and example search; compare against a fixed detector on labelled desk-object images and report misses and false matches.
- [x] Associate boxes with session IDs, test crossings, gaps and reacquisition on replay, and check optional masks on GPU.
- [x] Connect pinch-in-place and click selection with manual track labels. Verify gesture replay and browser fixture integration.
- [x] Add switchable edges, optical flow, trails, heatmaps, masks and a split-screen comparison. Keep effects separate from detector input.
- [x] Manual integrated demo: point at a real tool, pinch to select it, move your hand away, label it and check tracking. Try real desk objects, crossings and sustained combined load.

## 4. DEPTH + AR + GHOST — spatial experiments

[Phase 4 report and manual checklist](docs/phase-04-spatial.md)

- [x] Implement relative Depth Anything V2 Small and run a short synthetic CPU timing check. No physical measurements are shown.
- [x] Add an experimental point cloud, local Three.js scene and session-only note following an OMNI track.
- [x] Add optional pose and face landmarks, a line skeleton/avatar and a hand-controlled 3D cube. Verify model inference and browser initialization on fixtures.
- [ ] Test real-camera depth, note drift, occlusion and track loss; validate hand control and avatar movement with a person.
- [ ] Measure browser GPU and combined pipeline resources; perform extended stability testing. Consider world or marker anchoring and a rigged face-driven avatar.

## 5. SENTINEL + MEMORY — events and local recall

[Phase 5 progress and privacy notes](docs/phase-05-sentinel-memory.md)

- [x] Add an opt-in SQLite timeline for selections and inferred smoking-flag transitions, with explicit evidence labels and synthetic pipeline/browser checks.
- [ ] Build a shared event timeline with SQLite. Distinguish observed events from inferred ones; loss of tracking alone does not prove an object was removed.
- [ ] Add polygon zones, dwell rules, cooldowns and a dry-run view. Start with local notifications; require explicit permission for external actions.
- [ ] Offer opt-in last-seen search with timestamps and optional thumbnails. Add retention limits, a storage meter and deletion of linked images, embeddings and records.
- [ ] Compare simple label search against a small visual embedding index before adding a separate vector database.

## 6. CORTEX + VOICE — on-demand assistance

- [ ] Trial a compact local vision-language model on one selected crop or frame. Measure cold start, answer time, peak memory and whether the preview stays usable. Start with SmolVLM2-500M as a candidate, not a required dependency.
- [ ] Ground answers in visible regions and timestamps. Test uncertain or unreadable inputs and show the source frame rather than inventing details.
- [ ] Add push-to-talk, local transcription and a small set of reversible commands. Test optional speech output before considering wake-word support. Keep text input available.

## 7. LAB + FORGE — electronics and personalization

- [ ] Test OCR on component markings and multimeter displays. Compare lighting, focus and resolution before collecting a dataset or buying hardware.
- [ ] Overlay verified board-specific pinouts only after matching the board revision and orientation. Hide uncertain labels; never infer wiring from a language-model guess.
- [ ] Teach a new object from several reviewed examples. Try similarity matching first, then optional mask-assisted annotation and lightweight training if resources permit.
- [ ] Split evaluation by capture session, version datasets and weights, and allow rollback. Keep training separate from live monitoring.

## Integration and documentation

- [ ] Demonstrate a single workflow: find a board → select it by gesture → track it → read a marking → show a verified reference → optionally remember the event.
- [ ] Define tested combinations for a lightweight CPU profile, a CUDA live profile and an on-demand assistant profile. Mark unsupported combinations explicitly.
- [ ] Test long sessions, low disk, GPU exhaustion, camera restarts and stop/restart with multiple modules. Verify camera release and no unintended persistence.

**As each feature lands:** check it off only after a reproducible test. Add a short README usage note, required assets, measured cost and known limits. Put longer setup or benchmark notes in `docs/` only when needed. Record deferred experiments with the reason and a condition for retrying.
