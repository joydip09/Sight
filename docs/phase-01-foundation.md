# Phase 1 — Foundation

[Development log](README.md) · [Roadmap](../TODO.md)

## Goal and exit check

Keep one camera and one manual tracker running while feature modules start and stop. On the laptop, a single browser preview session switched Monitor → Face → Smoking → Face → Monitor. The selected `roi-1` reported `TRACKED` after every switch. The frame sequence advanced through 115, 170, 187 and 203 without changing the preview endpoint. The smoking provider changed from off to CUDA and back to off. The camera was released after Stop.

## Runtime contract

- `python/camera.py` owns capture. `stream.width`, `stream.height` and `stream.fps` are positive integer requests, defaulting to 640, 480 and 30. Hardware may choose another format. Actual dimensions come from decoded pixels, FPS from the capture counter. The buffer holds one newest unread frame.
- `python/foundation.py` defines `Scene`. ID and monotonic capture time are local to the running process, not wall time. A scene carries source width/height, boxes and event transitions. Boxes are `[x, y, width, height]` in unmirrored source pixels from the upper left, with a source, label, local track ID, selection and score or tracking status. The browser converts pointer positions inside the fitted image to normalized coordinates. IDs are not identities across sessions or profiles.
- Scenes expire after 650 ms. `web_preview.py` pairs each JPEG with its own metadata, rejects expired pairs and never draws old results over a newer frame. During sustained loss the preview clears; tracking and evidence state are reset. The user must reselect a region after a camera outage. A normal profile switch does not clear the ROI.
- `Module` owns a loader, processor, single worker, health record and release/close logic. `detection_pipeline.py` coordinates face → optional smoking and the independent CSRT tracker. Face and custom smoking intervals count processed frames. Face prediction continues between detector calls; cached smoking results are not new evidence. The motion fallback and active ROI update on every available processed frame.
- A worker accepts at most one outstanding job; there is no FIFO of old images. While busy, it skips work. The coordinator waits up to 80 ms per detector and 150 ms for ROI, not a hard end-to-end latency guarantee. Late answers are discarded. A late ROI update can finish privately; only the next fresh result is displayed. Replacing or clearing the ROI detaches the old tracker. Slow native calls cannot be forcibly cancelled from Python. Shutdown drains workers.
- Initial smoking startup warms the model before opening the webcam. Live activation loads it on the module worker. Pause retains state. Disabling drops the detector reference; the CUDA runtime and Python libraries can remain resident. An in-flight activation cannot reinstall a retired model. No new weights are required.
- RAM is process RSS from Linux `/proc`; GPU memory is device-wide on device 0 via optional NVML (`nvidia-ml-py` in the CUDA profile). Sampled at most once per second; unavailable readings are not zero. Module times include dispatch and wait, not just kernel time. Diagnostics show expiration and busy counts, fallback reasons and provider. Original snapshot and event formats are retained.

## Reproduce

From the project root, stop other webcam consumers before using `--camera`:

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python/.venv/bin/python -m pytest -q python/tests
python/.venv/bin/ruff check python
node --check python/web/monitor.js
python/.venv/bin/python -m python.benchmark --frames 60
python/.venv/bin/python -m python.benchmark --camera --frames 60
CUDA_VISIBLE_DEVICES='' python/.venv/bin/python -m python.benchmark --frames 20
python/.venv/bin/python -m python.soak --seconds 1800
```

Plugin autoload is disabled for tests to isolate unrelated system ROS plugins. The camera benchmark keeps a short clip in memory only, discards five startup frames and replays the same frames through each path. The `capture` row is dispatch overhead; use `capture_fps` for physical capture. The replay-only input is a deterministic moving textured square, not a person. It exercises tracking, not positive smoking classification. The soak uses that input, real detectors, CSRT, the browser preview encoder and a loopback HTTP consumer, not the laptop camera or a simulated clock. Temporary output is removed after the run.

## Measurement log

Laptop: RTX 4050 (6,141 MiB), 15 GiB system RAM, about 31 GiB free on the project volume. Existing environment and weights reused. No model downloads. Baseline source: `c75576f`. Requested 640 × 480 at 30 FPS. Observed 10.41 FPS before and 11.11 FPS after, zero capture drops in both 60-frame samples. Post-change median/p95 capture-to-reader age: 0.061/0.089 ms, excluding sensor exposure. These are separate webcam samples, not an FPS improvement claim.

| Path | Before, camera median / p95 ms | After, camera median / p95 ms | Before, replay median / p95 ms | After, replay median / p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Face | 11.751 / 11.990 | 12.023 / 15.297 | 11.556 / 11.765 | 11.787 / 16.577 |
| ROI only | 11.987 / 12.522 | 12.057 / 14.885 | 10.910 / 11.095 | 11.724 / 18.082 |
| Smoking profile | 20.872 / 21.262 | 18.522 / 23.020 | 15.349 / 15.603 | 16.712 / 33.656 |

The ROI microbenchmark measures the tracker directly. All 60 ROI frames returned a track in each sample. The original camera sample had detections in 60 frames; the second had detections in 36. The second benchmark overlapped another workload. Replay tail latency increased; repeat in isolation before drawing performance conclusions. No labelled accuracy claim. Separate CPU-only initialization selected `CPUExecutionProvider` and reported `CUDA unavailable`. Tests simulate failed reads, recovery, missing weights, stalled workers, expiration and cancellation. Physical disconnect/reconnect was not tested.

## Reliability notes

An initial short test passed but a longer trial lost the ROI around first model activation. The old deadline policy retired any late module, including CSRT. The fix separates a stale *result* from the ongoing ROI *selection*. A deliberately delayed worker test verifies that the next frame uses the same selection and not the old answer.
