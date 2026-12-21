# Sight

Local OpenCV laptop-camera fork of Peekaboo. Run `./sight` from this directory. The dashboard at http://127.0.0.1:8765/ opens in your browser. Choose camera 0 and **Save and start**. The first launch loads the model before opening the camera. Click **Stop** to release the webcam; closing the tab alone does not stop the process. Ctrl+C exits the dashboard. `./sight --port 8766` selects another port.

The webcam is opened by Python, not the browser. Close other webcam applications if it is busy. `stream.index` in config.yaml selects the device. The reader requests 640×480 at 30 FPS and a one-frame driver buffer; actual rate depends on the webcam and lighting. It retries failed reads and keeps only the latest frame. Frame age starts after the camera returns a frame and excludes browser rendering and sensor latency.

Face and smoking modes retain tracking, ROI selection, target cycling, live confidence and debounce controls, overlays, event history and snapshots. Snapshots and event logs are local under `snapshots/`; automatic snapshots on flag transitions are enabled by default. The single-class smoking model reports cues, not proof of smoking. Keep `models/best.onnx` and `models/face_detection_yunet_2023mar.onnx` locally; neither weights nor captures are in Git.

The smoking detector prefers CUDA, checks the active ONNX provider and retries startup on CPU if needed. Check Recent pipeline output for `inference_backend=CUDAExecutionProvider`. YuNet, capture, tracking and rendering use OpenCV on CPU. Both detector intervals default to 1.

Native preview: `python/.venv/bin/python python/detection_pipeline.py --camera 0`. Keys: r select ROI, x clear, t cycle, h history, q quit.

## New environment (not needed on this laptop)

Use Python 3.12: `python3 -m venv python/.venv`, then `python/.venv/bin/python -m pip install -r python/requirements-cuda.txt` on NVIDIA Linux, or choose `python/requirements.txt` instead for CPU. Do not mix the ONNX Runtime profiles. Restore both model files separately. Verify `cv2.TrackerCSRT_create` is present for ROI tracking. For tests, install `python/requirements-test.txt` in a separate test environment and run `python -m pytest -q python/tests` and `ruff check python`.
