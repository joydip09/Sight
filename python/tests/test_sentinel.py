import sqlite3


def test_timeline_is_opt_in_and_does_not_create_database(tmp_path):
    from python.sentinel import Timeline
    path = tmp_path / 'timeline.sqlite3'
    timeline = Timeline(path)
    assert not timeline.record(False, 'air', 'selection', 'observed', 'roi-1', frame_id=1)
    timeline.close()
    assert not path.exists()


def test_timeline_persists_explicit_evidence_and_is_readable(tmp_path):
    from python.sentinel import Timeline, read_events
    path = tmp_path / 'timeline.sqlite3'
    timeline = Timeline(path)
    assert timeline.record(True, 'air', 'selection', 'observed', 'roi-1', frame_id=12)
    assert timeline.record(True, 'smoking', 'started', 'inferred', 'face-4', frame_id=13)
    timeline.close()
    events = read_events(path)
    assert [(x['source'], x['kind'], x['evidence'], x['subject'], x['frame_id']) for x in events] == [
        ('smoking', 'started', 'inferred', 'face-4', 13), ('air', 'selection', 'observed', 'roi-1', 12)]
    assert all(x['timestamp'].endswith('Z') for x in events)
    assert sqlite3.connect(path).execute('SELECT count(*) FROM events').fetchone()[0] == 2
    assert path.stat().st_mode & 0o077 == 0


def test_missing_timeline_read_is_side_effect_free(tmp_path):
    from python.sentinel import read_events
    path = tmp_path / 'none' / 'events.sqlite3'
    assert read_events(path) == []
    assert not path.parent.exists()


def test_invalid_evidence_cannot_be_recorded(tmp_path):
    import pytest
    from python.sentinel import Timeline
    timeline = Timeline(tmp_path / 'events.sqlite3')
    with pytest.raises(ValueError):
        timeline.record(True, 'omni', 'removed', 'fact', 'obj-1', frame_id=1)
    timeline.close()
    assert not (tmp_path / 'events.sqlite3').exists()


def test_dashboard_validates_timeline_opt_in():
    import pytest
    from python.control_panel import _normalize_control_command
    assert _normalize_control_command({'timeline_enabled': True}) == {'timeline_enabled': True}
    with pytest.raises(ValueError):
        _normalize_control_command({'timeline_enabled': 'yes'})


def test_roi_selection_recorded_only_while_enabled(tmp_path, monkeypatch):
    import time
    from queue import Queue
    from types import SimpleNamespace
    import pytest
    from python import detection_pipeline as app
    from python.benchmark import replay
    from python.camera import StreamFrame, StreamStats
    from python.sentinel import read_events

    commands = Queue()
    frames = []

    class Done(Exception):
        pass

    def read(**kwargs):
        n = len(frames)
        if n == 5:
            raise Done
        if n == 0:
            commands.put({'roi_selection': [.1, .2, .2, .3]})
        if n == 1:
            commands.put({'timeline_enabled': True, 'roi_selection': [.2, .2, .2, .3]})
        if n == 3:
            commands.put({'timeline_enabled': False, 'roi_selection': [.3, .2, .2, .3]})
        return StreamFrame(replay(n), time.monotonic(), n+1)

    stream = SimpleNamespace(start=lambda: None, stop=lambda: None, read_latest=read,
                             stats=StreamStats(5, 0, 0, 0))
    preview = SimpleNamespace(url='test', publish=lambda image, meta: frames.append(meta), close=lambda: None)
    monkeypatch.setattr(app, 'WebPreview', lambda: preview)
    with pytest.raises(Done):
        app.run_preview(stream, app.DetectionPipeline(), app.Mode.MONITOR, tmp_path, commands, True)
    events = read_events(tmp_path / 'sentinel-events.sqlite3')
    assert [(event['source'], event['kind'], event['evidence'], event['frame_id']) for event in events] == [
        ('roi', 'selected', 'observed', 2)]
