import numpy as np
from python.config import load_config
from python.control_panel import PipelineProcess
from pathlib import Path


def test_local_defaults(tmp_path):
    assert load_config().stream.index == 0
    panel = PipelineProcess(Path.cwd(), tmp_path / 'config.yaml')
    assert panel.config()['stream']['index'] == 0


def test_reopen_and_release(monkeypatch):
    from python import camera
    opened = []
    class Capture:
        def __init__(self, index):
            assert index == 2
            opened.append(self)
            self.closed = False
        def set(self, *_): return True
        def isOpened(self): return True
        def read(self):
            if len(opened) == 1:
                return False, None
            return True, np.zeros((5, 5, 3), np.uint8)
        def release(self): self.closed = True
    monkeypatch.setattr(camera.cv2, 'VideoCapture', Capture)
    stream = camera.CameraStream(index=2, reconnect_delay=0.01).start()
    try:
        frame = stream.read_latest(timeout=1)
        assert frame.image.shape == (5, 5, 3)
        assert stream.stats.reconnects == 1
    finally:
        stream.stop()
    assert all(c.closed for c in opened)


def test_model_is_warm_before_first_capture(monkeypatch):
    from python import detection_pipeline as pipeline
    events = []
    monkeypatch.setattr(pipeline.DetectionPipeline, '_get_smoking_detector', lambda self: events.append('warm'))
    monkeypatch.setattr(pipeline, 'run_preview', lambda *a, **kw: events.append('preview'))
    monkeypatch.setattr('sys.argv', ['sight', '--mode', 'smoking', '--face-backend', 'haar'])
    pipeline.main()
    assert events == ['warm', 'preview']


def test_cuda_preference():
    from python.smoking_detector import inference_devices
    assert inference_devices(True) == [0, 'cpu']
    assert inference_devices(False) == ['cpu']
