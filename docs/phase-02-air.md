# Phase 2 — AIR: hand interaction

[Development log](README.md) · [Roadmap](../TODO.md)

## What works

AIR is a session-only browser feature, independent of Monitor, Face and Smoking. Start the webcam, select a tool under **Live controls → AIR**, then **Apply changes**. It starts off every time. No OS cursor movement, recording, microphone access, training or network inference is involved. The existing pointer controls still work.

| Tool | Gesture | Result |
| --- | --- | --- |
| Hand landmarks | Show one or two hands | 21 points per hand, connections and the model's handedness label |
| Pinch to select | Point, pinch briefly at a corner, move diagonally and separate thumb and index | A new CSRT region on the release frame |
| Air drawing | Pinch, trace, release | A preview-only stroke; **Clear ink** removes the drawing |
| Two-hand scaling | Pinch with both hands, position opposite corners, release both | Resize the proposed rectangle and start tracking it, not a zoom of the webcam |

A spread palm cancels the pending operation, not an already tracked ROI. Use **Clear ROI** to stop tracking. Releasing a pinch means separating thumb and index without spreading the whole hand. In one-hand tools, a second hand cancels rather than taking over. Ink retains up to 12 strokes of 256 points each in process memory; AIR off, sustained camera loss and shutdown clear it. Snapshots retain the original orientation and existing detector annotations, not the browser-only ink or hand layer.

## Implementation

- `python/air.py` wraps MediaPipe Hand Landmarker on CPU. A video-mode trial dropped a hand when switching directly from the pointing fixture to the two-hand fixture. Image mode re-detects hands on each input instead. The hand model is independent of the CUDA smoking model.
- `Gestures` measures thumb–index distance relative to palm width in image pixels. Begin at ≤0.32 palm widths, end at ≥0.55, each sustained for at least 140 ms. The tip cursor uses exponential smoothing with a 75 ms time constant. Missing hands, an open palm, a changed hand side, unexpected count, very small palm, low handedness confidence or a sample gap over 450 ms reset the interaction. Reject regions smaller than 20 source pixels on either axis. These are starting heuristics, not calibrated accuracy claims.
- `python/air_runtime.py` lazy-loads through the Phase 1 module worker, discards late results, resets unfinished gestures on manual commands and closes the task after outstanding calls drain. An unavailable model leaves the camera and mouse controls operational. Switch AIR off and apply before retrying. Scene metadata pairs normalized hand points with the source JPEG. Successful gesture selections use the existing ROI path and emit a frame-local `air` selection event, not a smoking event.
- `python/web/air.js` draws a separate high-DPI canvas inside the fitted image. **Mirror** flips the local display, not the detector input or handedness label. For a mirrored mouse box the source left edge is `1 − left − width`. Text stays readable.

## Installation and assets

After installing one Sight runtime profile, run from the project root:

```sh
python/.venv/bin/python -m pip install -r python/requirements-air.txt
python/.venv/bin/python -m python.setup_air
```

The installed MediaPipe 1.5.0 package declares Apache 2.0. The optional resolver selected flatbuffers 25.12.19 in place of 26.12.11. The MediaPipe package directory measured 63 MiB, excluding dependencies. [Google Hand Landmarker model bundle, float16 revision 1](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) is 7,819,105 bytes. The setup command checks SHA-256, refuses to replace unknown files and does not run on camera startup. The bundle is ignored by Git. Check the model's distribution terms separately before redistributing it; the Python package license is not a license determination for weights.

## Verification and limits

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python/.venv/bin/python -m pytest -q python/tests
python/.venv/bin/ruff check python
python/.venv/bin/python -m pip check
node --check python/web/air.js
node --check python/web/monitor.js
```

For the optional photo checks, set `AIR_FIXTURES` to a local directory containing [pointing_up.jpg](https://storage.googleapis.com/mediapipe-assets/pointing_up.jpg) and [right_hands.jpg](https://storage.googleapis.com/mediapipe-assets/right_hands.jpg). No external fixtures are required for deterministic gesture tests. The model test skips if the optional dependency or weights are absent.

- 96 tests passed with fixtures enabled. Synthetic sequences exercise 5 Hz input, noise, brief pinches, palm cancellation, occlusion, tool changes, reordered hands, drawing and scaling. An integration replay drove the actual CSRT tracker from a simulated pinch and then replaced the region by mouse command.
- On repeated Google sample images, the pointing pose returned one hand, the two-palm pose returned two, fist and thumbs-up returned rest, and victory was neutral. Warm median / p95 inference was 18.2 / 22.6 ms for pointing and 29.3 / 35.1 ms for two palms over 24 timed repeats per image. These repeated samples are not a representative accuracy dataset.
- The live laptop webcam had no hand in view. Monitor and AIR both sampled 16.7 FPS with zero capture drops. AIR measured about 10 ms without hands; RSS moved from 90 to 238 MiB, and GPU usage remained 474 MiB in those samples. The browser switched all tools and disabled the worker. A mirrored drag from 10% to 30% mapped to a source left edge of 70% and CSRT reported TRACKED. The AIR and mouse canvases matched at 2× pixel density on desktop and a 390 px viewport. Actual two-hand fixture landmarks rendered in both orientations.
- Separate Phase 1 replay, AIR disabled: one 12 s attempt stalled during model activation; another missed an ROI frame. A subsequent 30 s run passed with 297 frames, five switches, no missing ROI, no capture drops and one face deadline miss. The interrupted 30-minute gate remains open.

## Manual acceptance still needed

With a person in view, test both hands individually, then together. Repeat each selection tool ten times on a textured object. Count correct starts, missed releases and unintended selections. Try partial occlusion, changing lighting, moving out of frame, an open palm, a fist and ordinary desk activity. Confirm drawing does not start tracking, the existing mouse selection wins on conflict, and the ROI follows the object after the hand moves away. Repeat with Mirror and a smaller window. Record the actual camera rate and failure counts before tuning. Live physical pinch accuracy and handedness under different camera orientations remain unverified.
