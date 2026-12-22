import time
from queue import Queue
from types import SimpleNamespace

import pytest

from python import detection_pipeline as app
from python.benchmark import replay
from python.camera import StreamFrame, StreamStats
from python.tests.test_air import hand


def test_pinching_reaches_csrt_without_replacing_manual_controls(tmp_path, monkeypatch):
    commands = Queue()
    commands.put({'air_mode':'select'})
    frames = []
    closed = []

    class Detector:
        def detect(self, frame, now):
            n = len(frames)
            return [hand(x=.25 if n<4 else .51, y=.3 if n<4 else .59, gap=.15 if n<7 else .9)]

        def close(self):
            closed.append(True)

    class Done(Exception):
        pass

    def read(**kwargs):
        n = len(frames)
        if n == 13:
            raise Done
        if n == 11:
            commands.put({'air_mode':'off','roi_selection':[.1,.2,.2,.3]})
        time.sleep(.103)
        return StreamFrame(replay(n), time.monotonic(), n+1)

    monkeypatch.setattr(app, 'Hands', Detector)
    stream = SimpleNamespace(start=lambda: None, stop=lambda: None, read_latest=read,
                             stats=StreamStats(13,0,0,0))
    preview = SimpleNamespace(url='test', publish=lambda image, meta: frames.append(meta), close=lambda:None)
    monkeypatch.setattr(app,'WebPreview',lambda:preview)
    with pytest.raises(Done):
        app.run_preview(stream, app.DetectionPipeline(), app.Mode.MONITOR, tmp_path, commands, True)
    assert len([e for f in frames for e in f['events'] if e['source']=='air']) == 1
    assert frames[9]['boxes'][0]['status']=='DETECTED'
    assert frames[10]['boxes'][0]['id']=='roi-1'
    assert frames[11]['boxes'][0]['bbox'][:2] == [64,96]
    assert frames[12]['modules']['air']['provider']=='off'
    assert closed == [True]
