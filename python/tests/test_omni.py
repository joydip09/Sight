import numpy as np
import pytest


def hit(x, name='cup'):
    return dict(label=name, bbox=[x,10,20,20], confidence=.85)


def test_cross_gap_and_reacquisition():
    from python.omni import Tracks
    t = Tracks()
    for i in range(6):
        pair = [hit(10+12*i),hit(70-12*i)]
        if i%2:
            pair.reverse()
        tracks = t.update(pair, i*.1)
    assert {b['id']:b['bbox'][0] for b in tracks} == {'obj-1':70,'obj-2':10}
    assert t.update([], .6)==[]
    assert t.update([hit(94)],.7)[0]['id']=='obj-1'
    assert t.update([hit(94)],3)[0]['id']!='obj-1'


def test_pinch_select_and_manual_label():
    from python.air import Gestures
    from python.tests.test_air import hand
    g=Gestures()
    for i in range(4):
        out=g.update('select',[hand(gap=.2 if i<2 else .9)],i*.2,640,480)
    assert out['pick']==pytest.approx([.25,.3])
    from python.omni import Omni
    from python.detection_pipeline import ControlState
    from python.camera import StreamFrame
    from types import SimpleNamespace
    obj=Omni()
    obj.key=('fixed','')
    obj.lane.instance=SimpleNamespace(detect=lambda *_: [hit(20)])
    state=ControlState(omni_mode='fixed')
    packet=StreamFrame(np.zeros((60,100,3),np.uint8),1.,1)
    assert obj.step(packet,state,None,out)[0]['selected']
    state.object_id='obj-1'
    state.object_label='My mug'
    assert obj.step(packet,state,None,None)[0]['alias']=='My mug'
    obj.lane.close()


def test_tools_validate():
    from python.control_panel import _normalize_control_command as validate
    assert validate({'omni_query':'cup, mouse'})['omni_query']=='cup, mouse'
    for bad in [{'omni_mode':'invalid'},{'spectre':'evil'},{'object_id':'<foo>'},{'object_label':'x'*90}]:
        with pytest.raises(ValueError):
            validate(bad)


def test_effects_and_split_do_not_modify_source():
    from python.spectre import Effects
    from python.benchmark import replay
    for mode in ['edges','flow','heat','trails','masks']:
        fx=Effects()
        for i in [0,5]:
            frame=replay(i)
            item=dict(hit(160+i), id='obj-1',mask=[[160,160],[225,160],[225,225],[160,225]])
            output=fx.render(frame,mode,[item],.5)
            assert np.array_equal(frame,replay(i))
            assert np.array_equal(output[:,320:],frame[:,320:])
        assert not np.array_equal(output,frame)
