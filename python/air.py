"""Optional hand perception. All coordinates stay in the unmirrored source image."""
from contextlib import AbstractContextManager
from math import exp, hypot
from pathlib import Path

MODES = ('off', 'hands', 'select', 'draw', 'scale')
MODEL = Path(__file__).resolve().parents[1] / 'models' / 'hand_landmarker.task'


class Hands(AbstractContextManager):
    provider = 'MediaPipe CPU'
    fallback_reason = ''

    def __init__(self, path=MODEL):
        if not path.is_file():
            raise FileNotFoundError('Missing models/hand_landmarker.task; see AIR setup')
        import mediapipe as mp
        self.mp = mp
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path),
                                              delegate=mp.tasks.BaseOptions.Delegate.CPU),
            # Re-detect both hands on every sample. VIDEO tracking can retain
            # a stale crop when a second hand enters or a frame is skipped.
            running_mode=vision.RunningMode.IMAGE, num_hands=2,
            min_hand_detection_confidence=.55, min_hand_presence_confidence=.55,
            min_tracking_confidence=.5)
        self.task = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame, timestamp):
        # The browser launcher imports MODES. Keep OpenCV's Qt paths in the camera worker.
        import cv2

        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.task.detect(image)
        return [dict(side=labels[0].category_name, score=round(float(labels[0].score), 3),
                     points=[[round(p.x, 5), round(p.y, 5)] for p in landmarks])
                for landmarks, labels in zip(result.hand_landmarks, result.handedness)
                if labels and len(landmarks) == 21]

    def close(self):
        if self.task is not None:
            self.task.close()
            self.task = None

    def __exit__(self, *args):
        self.close()


def pose(hand, width, height):
    points = hand['points']

    def distance(i, j):
        return hypot((points[i][0]-points[j][0])*width, (points[i][1]-points[j][1])*height)

    span = distance(5, 17)
    if span < 14 or hand['score'] < .6:
        return 'uncertain', 1.
    ratio = distance(4, 8)/span
    extended = [distance(i, 0) > 1.12*distance(i-2, 0) for i in (8, 12, 16, 20)]
    if all(extended) and ratio >= .55:
        return 'palm', ratio
    if not extended[0] and distance(8, 0) < distance(5, 0)*1.08:
        return 'rest', ratio
    if ratio <= .32:
        return 'pinch', ratio
    return ('point' if extended[0] and not any(extended[1:]) else 'neutral'), ratio


def rectangle(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), abs(a[0]-b[0]), abs(a[1]-b[1])]


class Gestures:
    """Time-based pinch hysteresis. Never convert a missing hand into a release."""
    def __init__(self):
        self.ink = []
        self.reset()

    def clear(self):
        self.ink.clear()
        self.reset()

    def reset(self):
        self.active = False
        self.since = self.last = self.key = self.anchor = None
        self.tips = []
        self.stroke = []

    def update(self, mode, hands, now, width, height):
        out = {'mode': mode, 'hands': hands, 'status': 'No hands'}
        if mode == 'draw':
            out['ink'] = self.ink.copy()
        def cancel(message):
            self.reset()
            out['status'] = message
            return out

        if mode == 'hands' or not hands:
            return cancel(' · '.join(h['side'] for h in hands) or 'No hands')
        scale = mode == 'scale'
        if len(hands) != (2 if scale else 1):
            return cancel('Show two hands' if scale else 'Use one hand')
        ordered = sorted(hands, key=lambda h: h['points'][0][0])
        poses = [pose(h, width, height) for h in ordered]
        if any(kind in ('palm', 'uncertain', 'rest') for kind, _ in poses):
            return cancel('Cancelled' if self.active else 'Show index finger')
        key = mode, tuple(h['side'] for h in ordered), width, height
        if key != self.key or self.last is None or not 0 < now-self.last <= .45:
            self.reset()
        alpha = 1 if self.last is None else 1-exp(-(now-self.last)/.075)
        self.key, self.last = key, now
        tips = []
        for index, hand in enumerate(ordered):
            tip = [min(1., max(0., v)) for v in hand['points'][8]]
            if self.tips:
                tip = [a+alpha*(b-a) for a,b in zip(self.tips[index], tip)]
            tips.append(tip)
        self.tips = out['tips'] = tips
        tip = tips[0]
        out['status'] = 'Pointing' if poses[0][0] == 'point' else 'Pinch to begin'
        transition = (all(gap >= .55 for _, gap in poses) if self.active
                      else all(kind == 'pinch' for kind, _ in poses))
        if not transition:
            self.since = None
        elif self.since is None:
            self.since = now
        elif now - self.since >= .14:
            self.since = None
            if not self.active:
                self.active, self.anchor = True, tip
                transition = False
            else:
                if mode == 'draw':
                    if len(self.stroke) >= 2:
                        self.ink = (self.ink + [self.stroke])[-12:]
                    out.update(ink=self.ink.copy(), status='Pen up')
                    self.reset()
                    return out
                box = rectangle(tips[1] if scale else self.anchor, tip)
                self.reset()
                if box[2]*width >= 20 and box[3]*height >= 20:
                    out.update(selection=box, status='Region selected')
                elif not scale and box[2]*width < 20 and box[3]*height < 20:
                    out.update(pick=tip, status='Pinch released')
                else:
                    out['status'] = 'Drag a larger region'
                return out
        if self.active:
            if mode == 'draw':
                if not transition and len(self.stroke) < 256:
                    self.stroke.append([round(v,4) for v in tip])
                out.update(stroke=self.stroke.copy(), status='Drawing · release to keep')
            else:
                out.update(box=rectangle(tips[1] if scale else self.anchor, tip),
                           status='Release both to track' if scale else 'Drag · release to track')
        return out
