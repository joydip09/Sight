"""Bounded, single-owner module lanes and a frame-scoped scene contract."""
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
import os
import time

SCENE_TTL = 0.65


@dataclass(frozen=True)
class Scene:
    frame_id: int
    captured_at: float
    width: int
    height: int
    boxes: list[dict]
    events: list[dict]

    @classmethod
    def from_packet(cls, packet, boxes, events):
        height, width = packet.image.shape[:2]
        records = [dict(b, source=b.get('source', b['label'] if b['label'] in ('face', 'roi') else 'smoking'))
                   for b in boxes]
        return cls(packet.sequence, packet.captured_at, width, height, records, events)

    def valid(self, sequence, now):
        return self.frame_id == sequence and 0 <= now - self.captured_at <= SCENE_TTL


class Module:
    """No waiting jobs. A late native call drains in isolation; never reuse its result."""
    def __init__(self, name, factory, invoke, *, budget=.08, interval=1, preserve_state=False):
        self.preserve_state = preserve_state
        self.name, self.factory, self.invoke = name, factory, invoke
        self.budget, self.interval = budget, interval
        self.executor = ThreadPoolExecutor(1, thread_name_prefix='sight-'+name)
        self.instance = self.future = None
        self.loading = False
        self.elapsed = self.expired = self.skipped = 0
        self.error = ''

    def due(self, index):
        return (index - 1) % self.interval == 0

    def load(self, *, block=True):
        if self.future is not None:
            if not self.future.done():
                self.skipped += 1
                return False
            done, self.future = self.future, None
            if self.loading:
                self.loading = False
                self.instance = done.result()
        if self.instance is None:
            if block:
                self.instance = self.factory()
            else:
                self.loading = True
                self.future = self.executor.submit(self.factory)
                return False
        return True

    def process(self, *args, **kwargs):
        if not self.load():
            return None
        start = time.monotonic()
        self.future = self.executor.submit(self.invoke, self.instance, *args, **kwargs)
        done, _ = wait([self.future], timeout=self.budget)
        self.elapsed = round((time.monotonic() - start)*1000, 2)
        if not done:
            self.expired += 1
            self.error = 'deadline exceeded; discarded'
            # Never reuse late evidence. A tracker may resume once its update drains;
            # its geometry is hidden until a new frame produces a fresh result.
            if not self.preserve_state:
                self.instance = None
            return None
        completed, self.future = self.future, None
        try:
            value = completed.result()
            self.error = ''
            return value
        except Exception as exc:
            self.error = str(exc)[:160]
            raise

    def health(self):
        obj = self.instance
        provider = getattr(obj, 'provider', None) or getattr(obj, 'backend', 'OpenCV CPU')
        return dict(provider=provider if obj is not None else ('loading' if self.loading else 'off'),
                    ms=self.elapsed, interval=self.interval, expired=self.expired, skipped=self.skipped,
                    pending=int(self.future is not None and not self.future.done()),
                    reason=self.error or getattr(obj, 'fallback_reason', ''))

    def release(self):
        self.instance = None
        self.loading = False
        self.elapsed = 0
        self.error = ''
        if self.future is not None:
            self.future.cancel()
            if self.future.done():
                self.future = None

    def close(self):
        self.release()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.future = None


class Resources:
    """Sample process RSS and device-wide memory at most once per second."""
    def __init__(self):
        self.next_sample = 0
        self.values = {}
        self.gpu = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.gpu = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.handle = None

    def sample(self):
        now = time.monotonic()
        if now < self.next_sample:
            return self.values
        self.next_sample = now + 1
        values = {'rss_mib': None, 'gpu_mib': None, 'gpu_total_mib': None}
        try:
            with open('/proc/self/statm') as handle:
                values['rss_mib'] = int(handle.read().split()[1])*os.sysconf('SC_PAGE_SIZE')//1048576
        except (OSError, ValueError, IndexError):
            pass
        if self.handle is not None:
            try:
                info = self.gpu.nvmlDeviceGetMemoryInfo(self.handle)
                values.update(gpu_mib=info.used//1048576, gpu_total_mib=info.total//1048576)
            except self.gpu.NVMLError:
                pass
        self.values = values
        return values

    def close(self):
        if self.gpu:
            try:
                self.gpu.nvmlShutdown()
            except self.gpu.NVMLError:
                pass
            self.gpu = None
