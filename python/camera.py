"""Local OpenCV capture. Only the reader thread owns the device."""
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class StreamFrame:
    image: np.ndarray
    captured_at: float
    sequence: int


@dataclass(frozen=True)
class StreamStats:
    decoded_frames: int
    invalid_frames: int
    reconnects: int
    dropped_frames: int


class LatestFrameBuffer:
    def __init__(self):
        self.condition = threading.Condition()
        self.latest = None
        self.delivered = -1
        self.dropped_frames = 0

    def publish(self, frame):
        with self.condition:
            if self.latest is not None and self.latest.sequence > self.delivered:
                self.dropped_frames += 1
            self.latest = frame
            self.condition.notify_all()

    def read(self, *, after_sequence=-1, timeout=None):
        with self.condition:
            if not self.condition.wait_for(
                lambda: self.latest is not None and self.latest.sequence > after_sequence, timeout
            ):
                return None
            self.delivered = self.latest.sequence
            return self.latest


class CameraStream:
    def __init__(self, index=0, *, reconnect_delay=1.0, width=640, height=480, fps=30):
        self.requested = (width, height, fps)
        if type(index) is not int or index < 0:
            raise ValueError('Expected a non-negative camera index')
        self.index = index
        self.delay = max(0.05, reconnect_delay)
        self.buffer = LatestFrameBuffer()
        self.stop_event = threading.Event()
        self.reader = None
        self.sequence = self.invalid = self.reconnects = 0

    @property
    def stats(self):
        return StreamStats(self.sequence, self.invalid, self.reconnects, self.buffer.dropped_frames)

    def start(self):
        if not self.reader or not self.reader.is_alive():
            self.stop_event.clear()
            self.reader = threading.Thread(target=self._capture, name='sight-camera', daemon=True)
            self.reader.start()
        return self

    def stop(self):
        self.stop_event.set()
        if self.reader:
            self.reader.join(timeout=3)
            if self.reader.is_alive():
                print('camera_warning=driver still blocked in read', flush=True)

    def read_latest(self, *, after_sequence=-1, timeout=1.0):
        return self.buffer.read(after_sequence=after_sequence, timeout=timeout)

    def _capture(self):
        while not self.stop_event.is_set():
            cap = None
            try:
                cap = cv2.VideoCapture(self.index)
                if not cap.isOpened():
                    raise OSError('cannot open camera')
                width, height, fps = self.requested
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FPS, fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    captured = time.monotonic()
                    if not ok or frame is None or not frame.size:
                        self.invalid += 1
                        raise OSError('empty frame')
                    self.sequence += 1
                    self.buffer.publish(StreamFrame(frame, captured, self.sequence))
            except (cv2.error, OSError) as error:
                print(f'camera={self.index} error={error}; retrying', flush=True)
            finally:
                if cap is not None:
                    cap.release()
            if not self.stop_event.is_set():
                self.reconnects += 1
                self.stop_event.wait(self.delay)
