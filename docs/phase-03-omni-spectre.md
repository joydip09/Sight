# Phase 3 — OMNI + SPECTRE

[Development log](README.md) · [Roadmap](../TODO.md)

## What changed

The browser can now find objects, select one by click or pinch, name it for this session, and visualize motion or segmentation. Both modules start off. Saved camera settings and smoking thresholds are unchanged. No training, recording or cloud inference is needed.

- `python/omni.py`: fixed YOLO26n or YOLOE-26s segmentation. Text mode embeds up to 12 comma-separated names with a local CPU MobileCLIP2 encoder and releases it. Example mode uses the active CSRT box and a copy of its unfiltered source image to generate a visual prompt. The snapshot is held in RAM for initialization, not written to disk. Choose **Use ROI as example** again to replace it. A prompt change resets object tracks.
- The detector is loaded and warmed on demand through a Phase 1 worker. It requests GPU 0 when available with more than 1.5 GiB free, otherwise CPU. This is a starting check, not a hard VRAM guarantee. At most one outstanding job, 120 ms result budget. The dashboard displays model failures; switch off and reapply to retry. No old detections are drawn during a gap.
- Object IDs (`obj-N`) use class, predicted center and size with one-to-one greedy matching. Unmatched tracks can return for up to 0.9 seconds. Labels are session-only and expire with their track. Similar objects can swap IDs; this is not long-term recognition. Click the box or tag with overlays on. In AIR Select, a stationary pinch-release picks the smallest enclosing detection. A drag still sets a manual region. The object focus is separate from the original face/ROI cycle.
- `python/spectre.py`: Canny edges, reduced-resolution Farnebäck flow (hue = direction, brightness = speed), decaying frame-difference heatmap, 36-point track trails, and YOLOE polygon masks. The coverage control splits processed and original pixels. Mirror reverses the displayed sides. Detector inputs, manual ROI and saved snapshots keep their original pixels. Native OpenCV preview does not include these browser tools.

## Assets

[Ultralytics v8.4.0 release](https://github.com/ultralytics/assets/releases/tag/v8.4.0): `models/yoloe-26s-seg.pt`, `models/mobileclip2_b.ts`, `models/yolo26n.pt`. Combined size 276.96 MiB. All three SHA-256 values matched release metadata. `python/setup_omni.py` verifies downloads and refuses to overwrite unexpected files. The weights are Git-ignored. The optional requirements pin the Ultralytics CLIP tokenizer by commit; it was installed in the project environment. Ultralytics package metadata reports AGPL-3.0. Check the upstream terms for each weight and the MobileCLIP encoder before redistribution.

## Short automated checks

Run from the project root after the [setup steps](../README.md):

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python/.venv/bin/python -m pytest -q python/tests
python/.venv/bin/ruff check python
python/.venv/bin/python -m pip check
node --check python/web/objects.js
python/.venv/bin/python -m python.setup_omni
python/.venv/bin/python -m python.compare_omni /path/to/coco128
```

Used [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) in scratch storage. All 17 images containing any of the four requested classes, 49 annotated objects, input size 512, confidence 0.25, maximum 24 detections. Match predictions to one unused same-class annotation at IoU ≥0.5. Other classes are ignored. This is a small training-image sanity check, not held-out accuracy or a webcam benchmark.

| Category | YOLOE hits / misses / false | Fixed hits / misses / false |
| --- | ---: | ---: |
| Cup | 12 / 24 / 5 | 10 / 26 / 1 |
| Laptop | 0 / 3 / 0 | 1 / 2 / 0 |
| Mouse | 0 / 2 / 0 | 0 / 2 / 0 |
| Cell phone | 1 / 7 / 0 | 0 / 8 / 1 |
| Total | 13 / 36 / 5 | 11 / 38 / 2 |

Both ran on `cuda:0`. Median / p95 detection time was 8.2 / 24.1 ms for text and 5.6 / 10.2 ms for fixed classes, excluding setup. Neither detector is reliable for small objects in this sample. In a separate visual-prompt check, the phone in image 387 was matched after shifting the image left 65 px and down 50 px (0.390 confidence, 14-point mask). This tests translation, not generalization to a different phone.

An automated browser session replayed image 387 instead of opening the webcam. It picked the laptop, attached `Desk PC`, switched effects at 50% coverage, and used a phone ROI for example search with masks. Sampled device-wide memory was 811 / 6,141 MiB, process RSS 1,525 MiB. The unit suite covers synthetic crossing and reacquisition, pinch selection, labelling, command validation, split geometry and unchanged detector pixels.

## Manual checks left to the operator

1. Start Monitor, enable text search for a familiar tool, then compare fixed classes and a tight example ROI on the same desk. Count misses and unrelated matches.
2. Enable AIR Select. Point inside a box, pinch and release without dragging. Move your hand away, apply a name and move the object. Check click selection, Mirror and ordinary mouse ROI selection as well.
3. Cross two similar objects, briefly occlude one, then remove it for more than a second. Check ID swaps, recovery and label expiry. Try masks and split coverage under different lighting.
4. For extended use, monitor frame age, drops, RAM and free VRAM with the desired modules enabled. No long soak or live-camera trials were run for Phase 3.
