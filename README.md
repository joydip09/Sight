# Sight

Sight is a local computer vision workspace for a webcam and a browser. Today you can track faces, select a region to follow, inspect live overlays and save snapshots. Smoking cue detection is optional; a flag is a prompt to review the scene, not proof of smoking.

AIR adds hand interaction, OMNI searches for objects, SPECTRE changes how you see motion and shapes, and experimental spatial tools add relative depth and landmarks. See the [roadmap](TODO.md) and [phase reports](docs/README.md) for measurements and limitations.

Peekaboo was the stepping stone for Sight’s face tracking and live feedback.

![Sight dashboard showing the live controls and a tracked region on an illustrated demo input](docs/images/dashboard.png)

*Sight dashboard with a tracked region. The camera image is an illustrated demo input, not a live photograph.*

## Start the monitor

From the project directory, with the Python environment and models in place:

```sh
./sight
```

Open `http://127.0.0.1:8765/` if the browser doesn’t open automatically. Use `./sight --port 8766` to change ports.

1. In **Settings**, select the camera index, requested width, height, FPS and startup profile. **Monitor** runs the camera and optional manual ROI without loading detection models. **Face** adds tracking; **Smoking** adds cues near faces. Missing profiles default to Monitor. An explicit `mode` in `config.yaml` wins, including the existing smoking setting. **Start camera** saves settings and opens the preview.
2. Under **Live controls**, toggle features and choose **Apply changes** without restarting the camera. Smoking cues require face tracking. Turning off face tracking switches both off; a selected ROI stays active. Pause keeps the smoking model loaded; disabling it releases the detector. Confidence filters detections, not the probability that someone is smoking.
3. Choose **Select ROI** and drag over an object to track it. **Next target** cycles between detections and the tracked region. **Clear ROI** releases the region. Use the expand icon for full screen.
4. Choose **Stop camera** before closing the browser. Closing a tab alone does not release the webcam. Press Ctrl+C in the terminal to exit the dashboard.

Python opens the webcam. The browser receives a camera frame paired with its tracking data and draws labels and boxes separately at display resolution. Saved snapshots include annotations. By default, a new flag saves an image automatically. Images and the event log (`smoking_events.jsonl`) stay in `snapshots/` unless you choose another directory. These files, model weights and the virtual environment are excluded from Git by default.

## AIR · Hand interaction

Start the camera, choose a tool under **Live controls → AIR**, then **Apply changes**. Try **Hand landmarks** first. Turn on **Mirror** for a selfie-style view. The mouse still works.

- **Pinch to select:** touch thumb and index at one corner, hold briefly, drag diagonally, then separate the two fingers and hold to start tracking. Spread your whole palm to cancel instead.
- **Air drawing:** pinch to draw, release to keep the stroke. **Clear ink** erases the drawing.
- **Two-hand scaling:** pinch with both hands and move the two corners of a new region. Release both to track it.

AIR starts off each session. Mirror and ink affect only the preview, not saved images. On a new install, after installing the base environment, run `python/.venv/bin/python -m pip install -r python/requirements-air.txt` and `python/.venv/bin/python -m python.setup_air`. See [Phase 2](docs/phase-02-air.md) for timing, tests and limitations.

## OMNI + SPECTRE

Start the camera and open **Live controls**. Under **OMNI**, choose fixed classes or text search. Enter comma-separated names such as `cup, laptop, cell phone`, then **Apply changes**. For visual search, draw a tight **Select ROI** box, choose **Visual example**, and click **Use ROI as example**. Clear the ROI afterward if you only want the model's matches.

Click a detection or use AIR **Pinch to select** and release in place inside the box. Enter a name and press **Label**. Labels belong to the current track only. Under **SPECTRE** choose edges, optical flow, motion heatmap, trails or masks. Set coverage to 50% and apply for a split view. Masks need text or example search. These effects change the browser feed, not the detector input or snapshots.

For a fresh install, after the base profile run `python/.venv/bin/python -m pip install -r python/requirements-omni.txt` and `python/.venv/bin/python -m python.setup_omni`. See [Phase 3](docs/phase-03-omni-spectre.md) for model sources, the short comparison and manual checks.

## DEPTH + AR + GHOST

Under **Live controls → DEPTH · AR · GHOST**, choose a relative depth map or point cloud and apply. Depth colours are relative, not measurements. Enable pose or face landmarks separately. To attach a temporary note, first select an OMNI object; the note follows its tracked box and disappears while the object is not detected. The 3D experiment offers a line avatar and a cube; with AIR hand landmarks enabled, pinch to move the cube or pinch with both hands to scale it. These experimental tools are not world-anchored.

For a fresh install, install the AIR requirements as above and run `python/.venv/bin/python -m python.setup_spatial`. See [Phase 4](docs/phase-04-spatial.md) for model sources, performance and outstanding manual checks.

## SENTINEL · Event timeline

To record selection actions and inferred smoking-flag transitions, start the camera, enable **SENTINEL → Record events locally**, and apply. Recording starts off each session; review saved entries under **SENTINEL timeline**. The new timeline stores no images, but the existing smoking history and snapshot behavior are separate. See the [Phase 5 report](docs/phase-05-sentinel-memory.md) for storage, privacy and unfinished features.

## Install on a new machine

Use Python 3.12. From the project directory, create a virtual environment and install **one** runtime profile:

```sh
python3 -m venv python/.venv
# NVIDIA Linux with a compatible driver
python/.venv/bin/python -m pip install -r python/requirements-cuda.txt
# Or CPU only, instead of the command above
# python/.venv/bin/python -m pip install -r python/requirements.txt
```

Supply the weights separately or change their paths in Settings:

| File | Purpose | Without it |
| --- | --- | --- |
| `models/face_detection_yunet_2023mar.onnx` | YuNet face detection | Haar cascade |
| `models/best.onnx` | Custom smoking cue detection | OpenCV motion/plume heuristic |

The smoking model prefers CUDA and retries initialization on CPU if necessary. Check **Diagnostics** for `inference_backend=CUDAExecutionProvider`. Capture, YuNet, tracking and snapshot rendering run on CPU. CSRT tracking requires `cv2.TrackerCSRT_create` from OpenCV contrib.

## Performance and troubleshooting

- If the preview says **Waiting for camera**, close other webcam apps and check the camera index and device permissions.
- Capture defaults to 640 × 480 at 30 FPS. Compare the requested and measured format below the preview. Dropped frames count unread frames replaced by newer ones, not failed detections.
- **Module status** shows each provider and last processing time, process RAM and device-wide GPU memory when available. **Diagnostics** includes fallback reasons, busy skips and expired results. See [Phase 1](docs/phase-01-foundation.md) for the replay and soak commands.
- Frame age starts when OpenCV returns a frame and ends after processing. It excludes sensor exposure, network transfer and browser drawing. Both detector intervals default to one frame.
- For the native OpenCV preview, run `python/.venv/bin/python python/detection_pipeline.py --camera 0`. Keys: `r` select ROI, `x` clear, `t` cycle targets, `h` history, `q` quit.

## Tests

In a separate Python 3.12 test environment, install `python/requirements-test.txt`, then run `python -m pytest -q python/tests` and `ruff check python` from the repository root.
