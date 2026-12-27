"""Optional relative depth, landmark inference and transient object anchors."""
from pathlib import Path

import cv2
import numpy as np

try:
    from .foundation import Module
except ImportError:
    from foundation import Module

ROOT = Path(__file__).resolve().parents[1] / 'models'


def normalize_depth(depth, size):
    values = np.asarray(depth, dtype=np.float32).squeeze()
    values = np.nan_to_num(values, nan=0, posinf=0, neginf=0)
    values = cv2.resize(values, size, interpolation=cv2.INTER_LINEAR)
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-8:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip((values - lo) * (255 / (hi-lo)), 0, 255).astype(np.uint8)


class Depth:
    def __init__(self):
        import onnxruntime as ort
        path = ROOT / 'depth-anything-v2-small.onnx'
        if not path.is_file():
            raise FileNotFoundError('Missing depth model: run python -m python.setup_spatial')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        # CPU is predictable alongside the existing GPU detectors.
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        self.provider = self.session.get_providers()[0]
        self.name = self.session.get_inputs()[0].name

    def detect(self, image):
        h, w = image.shape[:2]
        # Dynamic transformer dimensions must be multiples of 14.
        scale = 350 / max(h, w)
        nw, nh = max(14, round(w*scale/14)*14), max(14, round(h*scale/14)*14)
        rgb = cv2.cvtColor(cv2.resize(image, (nw, nh)), cv2.COLOR_BGR2RGB).astype(np.float32)/255
        rgb = (rgb - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
        inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        output = self.session.run(None, {self.name: inp})[0]
        return normalize_depth(output, (w, h))


class Landmarks:
    def __init__(self, kind):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.kind = kind
        path = ROOT / ('pose_landmarker_lite.task' if kind == 'pose' else 'face_landmarker.task')
        if not path.is_file():
            raise FileNotFoundError('Missing landmark model: run python -m python.setup_spatial')
        base = python.BaseOptions(model_asset_path=str(path))
        if kind == 'pose':
            self.task = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=base))
        else:
            self.task = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=base))
        self.provider = 'MediaPipe CPU'

    def detect(self, frame):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.task.detect(image)
        groups = result.pose_landmarks if self.kind == 'pose' else result.face_landmarks
        if not groups:
            return []
        return [[round(p.x, 4), round(p.y, 4), round(p.z, 4),
                 round(getattr(p, 'visibility', 1) or 0, 3)] for p in groups[0]]

    def close(self):
        self.task.close()


class Anchor:
    def __init__(self):
        self.id = None
        self.text = ''

    def pin(self, text, boxes):
        selected = next((b for b in boxes if b.get('selected') and b.get('source') == 'omni'), None)
        if not selected or not text:
            return False
        self.id, self.text = selected['id'], text[:120]
        return True

    def update(self, boxes):
        box = next((b for b in boxes if b.get('id') == self.id and b.get('source') == 'omni'), None)
        return {'text': self.text, 'bbox': box['bbox']} if box and self.text else None


class Spatial:
    def __init__(self):
        self.lanes = {name: Module(name, factory, lambda obj, img: obj.detect(img), budget=.15, preserve_state=True)
                      for name, factory in [('depth', Depth), ('pose', lambda: Landmarks('pose')),
                                            ('mesh', lambda: Landmarks('mesh'))]}
        self.failures = {}
        self.anchor = Anchor()

    def step(self, image, view, pose, mesh):
        values = {}
        for name, enabled in [('depth', view != 'off'), ('pose', pose), ('mesh', mesh)]:
            lane = self.lanes[name]
            if not enabled:
                if lane.instance is not None or lane.future is not None:
                    self._release(lane)
                self.failures.pop(name, None)
                continue
            if name in self.failures:
                continue
            try:
                if lane.load(block=False):
                    result = lane.process(image)
                    if result is not None:
                        values[name] = result
            except Exception as exc:
                self._release(lane)
                self.failures[name] = str(exc)[:150]
                lane.error = self.failures[name]
        return values

    @staticmethod
    def _release(lane):
        obj, future, loading = lane.instance, lane.future, lane.loading
        lane.release()
        if future is not None and not future.done():
            def cleanup(done):
                value = obj
                if loading and not done.cancelled() and done.exception() is None:
                    value = done.result()
                if value is not None and hasattr(value, 'close'):
                    value.close()
            future.add_done_callback(cleanup)
        elif obj is not None and hasattr(obj, 'close'):
            obj.close()
        elif loading and future is not None and not future.cancelled() and future.exception() is None:
            value = future.result()
            if hasattr(value, 'close'):
                value.close()

    def close(self):
        for lane in self.lanes.values():
            self._release(lane)
            lane.close()
