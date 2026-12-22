"""AIR lifecycle and dispatch on the existing frame scheduler."""
try:
    from .air import Gestures
    from .foundation import Module
except ImportError:
    from air import Gestures
    from foundation import Module


class Air:
    def __init__(self, factory):
        self.lane = Module('air', factory, lambda obj, frame, ts: obj.detect(frame, ts),
                           preserve_state=True)
        self.gestures = Gestures()
        self.mode = 'off'
        self.failure = ''

    def disable(self):
        lane = self.lane
        obj, future, loading = lane.instance, lane.future, lane.loading
        lane.release()
        if future is not None and (obj is not None or loading):
            def drain(job):
                if obj is not None:
                    obj.close()
                elif not job.cancelled() and job.exception() is None:
                    job.result().close()
            future.add_done_callback(drain)
        elif obj is not None:
            obj.close()
        self.mode = 'off'
        self.gestures.clear()
        self.failure = ''

    def close(self):
        self.disable()
        self.lane.close()

    def step(self, packet, state):
        mode = state.air_mode
        if mode != self.mode:
            self.gestures.reset()
            if mode == 'off':
                self.disable()
            self.mode = mode
        manual = state.air_clear or state.roi_clear or state.roi_selection is not None
        if state.air_clear:
            self.gestures.clear()
            state.air_clear = False
        if mode == 'off':
            return None
        result = {'mode': mode, 'hands': [], 'status': 'Loading AIR'}
        if self.failure:
            return dict(result, status=self.failure)
        try:
            if not self.lane.load(block=False):
                self.gestures.reset()
                return result
            hands = self.lane.process(packet.image, packet.captured_at)
        except Exception as exc:
            self.disable()
            self.mode = mode
            self.failure = self.lane.error = f'AIR unavailable: {exc}'[:150]
            return dict(result, status=self.failure)
        if manual or hands is None:
            self.gestures.reset()
            return dict(result, status='Cancelled' if manual else 'Waiting for hands')
        height, width = packet.image.shape[:2]
        result = self.gestures.update(mode, hands, packet.captured_at, width, height)
        if 'selection' in result:
            state.roi_selection = tuple(result['selection'])
        return result
