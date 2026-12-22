from python.tests.test_air import hand
from python.air import Gestures
from python.control_panel import _normalize_control_command
import pytest


def test_draw_and_cancel():
    g = Gestures()
    for i,x in enumerate([.3,.3,.35,.4]):
        out = g.update('draw',[hand(x=x,gap=.15)],i*.2,640,480)
    assert len(out['stroke']) >= 3 and 'selection' not in out
    assert not g.update('draw',[hand(palm=True)],.8,640,480).get('stroke')


def test_commit_drawing_only_on_explicit_release():
    g = Gestures()
    for i,x in enumerate([.3,.3,.35,.4,.4,.4]):
        out = g.update('draw',[hand(x=x,gap=.15 if i<4 else .8)],i*.2,640,480)
    assert len(out['ink']) == 1 and 'selection' not in out
    assert g.update('draw',[],1.2,640,480)['ink'] == out['ink']
    g.clear()
    assert not g.update('draw',[],1.4,640,480)['ink']


def test_two_hand_scale_with_reordered_hands():
    g = Gestures()
    for i in range(6):
        gap = .2 if i<4 else .8
        pair = [hand(gap=gap), hand(x=.6+i*.02,y=.62,gap=gap,side='Left')]
        out = g.update('scale',pair[::-1] if i%2 else pair,i*.2,640,480)
        if i == 2:
            assert out['box'][2] > .3
    assert out['selection'][2] > .38


def test_air_live_commands():
    assert _normalize_control_command({'air_mode':'draw','air_clear':True}) == {'air_mode':'draw','air_clear':True}
    with pytest.raises(ValueError):
        _normalize_control_command({'air_mode':'bad'})


def test_failed_model_is_isolated_and_does_not_retry_every_frame():
    from python.air_runtime import Air
    from python.camera import StreamFrame
    from python.benchmark import replay
    from python.detection_pipeline import ControlState
    attempts = []

    def unavailable():
        attempts.append(1)
        raise FileNotFoundError('missing weights')

    air = Air(unavailable)
    state = ControlState(air_mode='hands')
    frame = StreamFrame(replay(0), 1, 1)
    try:
        assert air.step(frame, state)['status']=='Loading AIR'
        air.lane.future.exception(timeout=1)
        for _ in range(5):
            assert 'missing weights' in air.step(frame, state)['status']
        assert len(attempts)==1
        state.air_mode='off'
        assert air.step(frame,state) is None
    finally:
        air.close()


def test_pinching_while_switching_tools_does_not_commit_old_box():
    g=Gestures()
    for i in range(3):
        g.update('select',[hand(gap=.1)],i*.2,640,480)
    for i in range(3,6):
        out=g.update('draw',[hand(x=.6,y=.6)],i*.2,640,480)
        assert 'selection' not in out and not out['ink']
