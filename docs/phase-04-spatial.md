# Phase 4 — DEPTH + AR + GHOST (experimental)

## Implemented

Depth Anything V2 Small runs on demand via ONNX Runtime CPU with a reduced input resolution and a 150 ms per-frame budget. It produces a normalized relative inverse-depth visualization: brighter means nearer according to the model, not meters or a calibrated distance. The normalization is per-frame, so colours are not comparable across time. Results that exceed the worker deadline are discarded; the unmodified preview may appear between depth frames.

The browser can show a coarse 64×48 relative-depth point cloud, a MediaPipe pose skeleton and face landmarks. A small local Three.js/WebGL scene offers a wireframe cube and pose-driven line avatar. Enable AIR hand landmarks: pinch with one hand to move the cube, and pinch with two hands to scale it. These are screen-relative experiments, not calibrated 3D or world tracking. They do not control the computer. The avatar is a line skeleton, not a rigged or face-driven character.

Select an OMNI object and pin a short, session-only note. Its placement follows that session's tracked box; it is hidden when the box is not freshly detected and reappears if the same track returns. This is an object-space overlay, not a fixed world or marker anchor; track swaps can move the note to the wrong object. Notes are not persisted. All new model processing is off by default. Browser overlays do not alter detector inputs or saved snapshots. Depth view overrides the SPECTRE display while enabled. Pose and face data are sensitive and remain local in process memory and the existing browser preview stream.

## Setup

The base requirements include ONNX Runtime. For pose and face, install the optional AIR MediaPipe requirement documented in the README, then run:

```sh
python/.venv/bin/python -m python.setup_spatial
```

The script downloads into `models/`, verifies SHA-256, and refuses to overwrite unexpected existing files. Assets:

- `depth-anything-v2-small.onnx`: 99,060,839 bytes, SHA-256 `afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c`, ONNX conversion from `onnx-community/depth-anything-v2-small` on Hugging Face. The hash was checked against its repository LFS metadata.
- `pose_landmarker_lite.task`: 5,777,746 bytes, SHA-256 `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`, MediaPipe public model storage.
- `face_landmarker.task`: 3,758,596 bytes, SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`, MediaPipe public model storage. These two hashes record the downloaded versions, not independent signatures.

Three.js 0.159.0 is bundled locally under its MIT license (`python/web/THREE-LICENSE.txt`); no browser CDN is required. Check the original model and conversion license terms before redistribution. Weights are ignored by Git.

## Verification

- Full tests: 105 passed, 2 expected warnings. Ruff, JavaScript syntax, pip check and asset checks passed.
- Depth on 640×480 random synthetic frames after warmup: eight CPU samples, median 126.4 ms and p95 143.8 ms. This is a small implementation smoke check, not a webcam benchmark or accuracy measurement. The 150 ms deadline was occasionally exceeded in the synthetic browser replay, so results were dropped.
- MediaPipe smoke checks: 33 pose landmarks on an Ultralytics public sample image and 478 face landmarks on OpenCV's Lena sample image. No accuracy evaluation was performed.
- Browser test with synthetic frames: the local WebGL scene initialized; depth returned a 48-row point cloud; the cube became visible; pose and face workers initialized. Simulated pinch coordinates moved the cube, and a simulated pose produced 28 line vertices. No JavaScript errors observed. This does not validate a person, gesture quality, or actual anchor drift.

## Remaining checks and limitations

1. With a real camera, compare depth at different distances and under changes in light, and test how often the depth preview drops frames.
2. Select a real tracked object, attach a note, move and occlude it, and check drift, track loss, reacquisition and ID swaps. This is not a world-stable anchor.
3. Test hand-controlled cube movement and scaling, mirrored display, face/pose overlays and line avatar with a person. Tune smoothing and hysteresis if needed; the cube pinch currently has no dwell or hysteresis.
4. Measure browser GPU usage while depth, OMNI and landmarks run together and perform a longer stability test. No live-camera, combined-resource, occlusion, privacy-network or soak tests were run for Phase 4.
5. Consider a rigged face-driven avatar or marker/world anchoring as future work. The current line avatar and box anchor do not meet those stronger interpretations.
