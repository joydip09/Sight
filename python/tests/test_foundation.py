import numpy as np
import pytest

from python.config import load_config
from python.detection_pipeline import DetectionPipeline, Mode


def test_replay_is_repeatable_and_camera_free():
    from python.benchmark import replay
    assert np.array_equal(replay(12), replay(12))
    assert not np.array_equal(replay(12), replay(13))


def test_monitor_default_respects_legacy_modes(tmp_path):
    path = tmp_path / 'config.yaml'
    assert load_config(path).mode == 'monitor'
    path.write_text('mode: smoking\nstream: {width: 800, height: 600, fps: 20}\n')
    config = load_config(path)
    assert config.mode == 'smoking'
    assert (config.stream.width, config.stream.height, config.stream.fps) == (800,600,20)
    for key in ('width','height','fps'):
        path.write_text(f'stream: {{{key}: -1}}')
        with pytest.raises(ValueError):
            load_config(path)


def test_late_work_is_bounded_and_cancelled():
    from threading import Event
    from python.foundation import Module
    gate = Event()
    module = Module('slow', object, lambda _, frame: gate.wait(1) and frame, budget=.01)
    try:
        assert module.load()
        assert module.process(1) is None
        for i in range(100):
            assert module.process(i+2) is None
        assert module.health()['pending'] == 1
        module.release()
        gate.set()
        assert module.health()['provider'] == 'off'
    finally:
        gate.set()
        module.close()


def test_scene_expiry_and_coordinates():
    from python.foundation import Scene
    from python.camera import StreamFrame
    packet = StreamFrame(np.zeros((120, 200, 3), np.uint8), 3., 42)
    scene = Scene.from_packet(packet, [{'label':'face','bbox':[1,2,3,4],'id':'7','confidence':0.8}], [])
    assert (scene.frame_id, scene.width, scene.height) == (42,200,120)
    assert scene.boxes[0]['source'] == 'face'
    assert scene.valid(42, 3.05) and not scene.valid(41, 3.05) and not scene.valid(42, 4.)


def test_late_roi_drops_only_the_result_not_the_selection():
    from threading import Event
    from python.foundation import Module
    gate = Event()
    lane = Module('roi', object, lambda obj, frame: gate.wait(1) and frame, budget=.01,
                  preserve_state=True)
    try:
        lane.load()
        original = lane.instance
        assert lane.process(1) is None
        gate.set()
        lane.future.result(timeout=1)
        lane.budget = 1
        assert lane.process(2) == 2
        assert lane.instance is original
    finally:
        gate.set()
        lane.close()


def test_disabled_smoking_never_loads(monkeypatch):
    pipeline = DetectionPipeline()
    monkeypatch.setattr(pipeline,'_get_smoking_detector', lambda: pytest.fail('disabled model loaded'))
    pipeline.configure_smoking(enabled=False, paused=False, min_hits=5, clear_after_frames=20)
    pipeline.track(np.zeros((200, 300, 3), np.uint8), Mode.SMOKING)


def test_monitor_switches_and_health(tmp_path):
    pipeline = DetectionPipeline(smoking_model=str(tmp_path/'missing.onnx'))
    image = np.zeros((240, 320, 3), np.uint8)
    assert pipeline.track(image, Mode.MONITOR) == []
    assert pipeline.health()['face']['provider'] == 'off'
    with pytest.warns(RuntimeWarning, match='not found'):
        pipeline.track(image, Mode.SMOKING)
    assert pipeline.health()['smoking']['reason'] == 'weights missing'
    pipeline.track(image, Mode.FACE)
    assert pipeline.smoking_detector is None
    assert pipeline.health()['face']['ms'] > 0
    pipeline.close()


def test_cancel_pending_load_does_not_reinstall_retired_model():
    from threading import Event
    from python.foundation import Module
    gate, started = Event(), Event()
    models = []

    def factory():
        models.append(object())
        started.set()
        gate.wait(1)
        return models[-1]

    lane = Module('model', factory, lambda obj: obj)
    try:
        assert not lane.load(block=False)
        assert started.wait(.5)
        lane.release()
        assert not lane.load(block=False)
        gate.set()
        lane.future.result(timeout=1)
        assert lane.load()
        assert len(models) == 2 and lane.instance is models[1]
    finally:
        gate.set()
        lane.close()


def test_replay_roi_stays_selected_across_module_changes(tmp_path, monkeypatch):
    from queue import Queue
    from types import SimpleNamespace
    import time
    from python import detection_pipeline as app
    from python.benchmark import replay
    from python.camera import StreamFrame, StreamStats

    commands = Queue()
    commands.put({'roi_selection': [.25, 1/3, .125, 1/6]})
    scenes = []
    modes = iter(['monitor', 'face', 'monitor', 'face', 'monitor'])

    class Done(Exception):
        pass

    def read(**kw):
        profile = next(modes, None)
        if not profile:
            raise Done
        commands.put({'mode': profile})
        return StreamFrame(replay(len(scenes)), time.monotonic(), len(scenes)+1)

    stream = SimpleNamespace(start=lambda: None, stop=lambda: None, read_latest=read,
                             stats=StreamStats(5,0,0,0))
    preview = SimpleNamespace(url='local', publish=lambda frame, meta: scenes.append(meta), close=lambda: None)
    monkeypatch.setattr(app, 'WebPreview', lambda: preview)
    with pytest.raises(Done):
        app.run_preview(stream, DetectionPipeline(), Mode.MONITOR, tmp_path, commands, True)
    assert [s['frame_id'] for s in scenes] == [1,2,3,4,5]
    assert all(any(b['id']=='roi-1' and b['status']!='LOST' for b in s['boxes']) for s in scenes)
    assert all(s['modules']['smoking']['provider']=='off' for s in scenes)


def test_camera_settings_and_monitor_roundtrip(tmp_path):
    from python.control_panel import PipelineProcess
    panel = PipelineProcess(tmp_path, tmp_path / 'config.yaml')
    form = panel.config()
    form['stream'].update(width=1280, height=720, fps=25)
    assert panel.save_config(form) == form
    assert panel.config() == form
    form['stream']['fps'] = True
    with pytest.raises(ValueError):
        panel.save_config(form)
    assert panel.config()['stream']['fps'] == 25


def test_rejects_frames_after_expiry_even_without_next_camera_frame():
    import time
    from python.web_preview import _LatestJpegFrame
    frames = _LatestJpegFrame()
    try:
        frames.publish(np.zeros((64,64,3),np.uint8), {'frame_id': 1, 'captured_at': time.monotonic()-1})
        assert frames.wait_for_frame(0, timeout=.1) is None
    finally:
        frames.close()
