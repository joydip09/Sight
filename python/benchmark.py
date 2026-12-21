"""Compare detector paths on the same in-memory input; never save camera pixels."""
import argparse
import json
import resource
import time

import cv2
import numpy as np

from .camera import CameraStream
from .config import load_config
from .detection_pipeline import DetectionPipeline, Mode
from .tracking import RoiTracker


_TEXTURE = np.random.default_rng(42).integers(0, 256, (80, 80, 3), dtype=np.uint8)


def replay(index):
    image = np.full((480, 640, 3), 42, np.uint8)
    left = 160 + round(30 * np.sin(index / 12))
    image[160:240, left:left+80] = _TEXTURE
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=60)
    parser.add_argument('--camera', action='store_true', help='Use the configured webcam instead of synthetic input')
    args = parser.parse_args()
    if args.frames < 2:
        parser.error('Need at least two frames')
    cfg = load_config()
    samples = []
    if args.camera:
        if args.frames > 120:
            parser.error('Camera benchmark holds up to 120 frames in memory')
        camera = CameraStream(cfg.stream.index, width=cfg.stream.width,
                              height=cfg.stream.height, fps=cfg.stream.fps).start()
        last = -1
        ages = []
        try:
            for i in range(args.frames + 5):
                packet = camera.read_latest(after_sequence=last, timeout=4)
                if packet is None:
                    raise RuntimeError('Camera did not deliver a frame')
                last = packet.sequence
                if i >= 5:
                    ages.append((time.monotonic() - packet.captured_at)*1000)
                    samples.append(packet)
            rate = (len(samples)-1)/(samples[-1].captured_at-samples[0].captured_at)
            print(json.dumps({'capture_fps': round(rate, 2), 'drops': camera.stats.dropped_frames,
                              'shape': samples[0].image.shape, 'capture_age_ms': np.percentile(ages,[50,95]).tolist()}))
        finally:
            camera.stop()
    frames = [s.image for s in samples] or [replay(i) for i in range(min(args.frames, 60))]
    for path in ('capture', 'face', 'roi', 'smoking'):
        pipeline = DetectionPipeline(face_backend=cfg.face_backend, yunet_model=cfg.yunet_model,
                                     smoking_model=cfg.smoking_model, smoking_confidence=cfg.smoking_confidence)
        roi = RoiTracker()
        if path == 'roi':
            roi.select_bbox(frames[0], (160, 160, 80, 80))
        if path in ('face', 'smoking'):
            pipeline.track(frames[0], Mode(path))
        durations = []
        hits = 0
        for i in range(args.frames):
            frame = frames[i % len(frames)]
            start = time.perf_counter()
            if path == 'roi':
                hits += int(roi.update(frame)[1].value != 'LOST')
            elif path != 'capture':
                hits += int(bool(pipeline.track(frame, Mode(path))))
            else:
                cv2.mean(frame[:1, :1])  # dispatch-only control, not a camera FPS estimate
            durations.append((time.perf_counter()-start)*1000)
        print(json.dumps({'path': path, 'frames': args.frames, 'nonempty': hits,
                          'median_ms': round(float(np.median(durations)), 3),
                          'p95_ms': round(float(np.percentile(durations, 95)), 3),
                          'peak_rss_mib': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)}))
        roi.clear()
        if hasattr(pipeline, 'close'):
            pipeline.close()


if __name__ == '__main__':
    main()
