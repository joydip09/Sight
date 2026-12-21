"""Paced end-to-end replay. Exercises the real preview encoder, without opening a camera."""
import argparse
import json
import tempfile
import threading
import time
from pathlib import Path
from queue import Queue
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np

from . import detection_pipeline as app
from .benchmark import replay
from .camera import CameraStream, StreamFrame
from .config import load_config


class Replay(CameraStream):
    def _capture(self):
        while not self.stop_event.is_set():
            self.sequence += 1
            image = replay(self.sequence)
            self.buffer.publish(StreamFrame(image, time.monotonic(), self.sequence))
            self.stop_event.wait(.1)


def run(seconds):
    stream = Replay(fps=10)
    config = load_config()
    pipeline = app.DetectionPipeline(face_backend=config.face_backend, yunet_model=config.yunet_model,
                                     smoking_model=config.smoking_model)
    commands = Queue(maxsize=32)
    commands.put({'roi_selection': [0.25, 1/3, .125, 1/6], 'snapshot_on_quit_smoking': False})
    preview = app.WebPreview()
    errors = []
    started = time.monotonic()
    ages, rss, gpu = [], [], []
    counter = last = switches = missing = peak_pending = 0
    gap = max_gap = 0
    expired = {}
    modes = ['monitor', 'face', 'smoking', 'face']
    providers = set()
    stop = threading.Event()
    original = stream.read_latest

    class Finished(Exception):
        pass

    def read(**kw):
        if stop.is_set():
            raise Finished
        return original(**kw)

    def produce(directory):
        try:
            with patch.object(app, 'WebPreview', return_value=preview), patch.object(stream, 'read_latest', read):
                app.run_preview(stream, pipeline, app.Mode.MONITOR, directory, commands, True)
        except Finished:
            pass
        except Exception as exc:
            errors.append(exc)

    with tempfile.TemporaryDirectory() as root:
        worker = threading.Thread(target=produce, args=(Path(root),))
        worker.start()
        seq = 0
        try:
            while time.monotonic()-started < seconds:
                if errors:
                    raise errors[0]
                with urlopen(preview.url.replace('preview.mjpg', f'frame?after={seq}'), timeout=4) as response:
                    if response.status == 204:
                        raise RuntimeError('no fresh preview for 1s')
                    seq, meta = json.loads(response.readline())
                    jpeg = response.read()
                    assert jpeg.startswith(b'\xff\xd8') and jpeg.endswith(b'\xff\xd9')
                if meta.get('waiting'):
                    continue
                assert meta['frame_id'] > last and meta['age_ms'] <= 650
                assert time.monotonic() - meta['captured_at'] < .65
                last = meta['frame_id']
                tracked = any(b['label']=='roi' and b['status'] != 'LOST' for b in meta['boxes'])
                missing += not tracked
                gap = 0 if tracked else gap + 1
                max_gap = max(max_gap, gap)
                assert gap < 5, ('tracking lost', meta['modules'])
                expired = {k: v['expired'] for k, v in meta['modules'].items()}
                counter += 1
                ages.append(meta['age_ms'])
                providers.add(meta['modules']['smoking']['provider'])
                for value in meta['modules'].values():
                    assert value['pending'] <= 1
                    peak_pending = max(peak_pending, value['pending'])
                for key, series in [('rss_mib', rss), ('gpu_mib', gpu)]:
                    if meta['resources'][key] is not None:
                        series.append(meta['resources'][key])
                elapsed = time.monotonic()-started
                period = min(30, max(1, seconds/6))
                if elapsed >= (switches+1)*period and elapsed < seconds:
                    switches += 1
                    commands.put_nowait({'mode': modes[switches%len(modes)]})
        finally:
            stop.set()
            worker.join(10)
            if worker.is_alive():
                raise RuntimeError('worker did not exit')
        if errors:
            raise errors[0]
    result = dict(seconds=round(elapsed, 2), frames=counter, drops=stream.stats.dropped_frames,
                  switches=switches, missing_roi=missing, max_gap=max_gap, expired=expired, max_pending=peak_pending,
                  age_ms=np.percentile(ages,[50,95]).tolist(), rss_peak=max(rss, default=None),
                  gpu_peak=max(gpu, default=None), providers=sorted(providers),
                  rss_last=rss[-1] if rss else None)
    print(json.dumps(result), flush=True)
    assert missing <= counter * .001 and counter >= seconds * 5 and switches >= 1
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=1800)
    args = parser.parse_args()
    if args.seconds < 5:
        parser.error('Use at least five seconds')
    run(args.seconds)
