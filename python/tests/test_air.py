import os
from pathlib import Path

import numpy as np
import pytest


def hand(x=.25, y=.3, gap=.9, side='Right', palm=False, fist=False):
    points = [[x,y+.25] for _ in range(21)]
    for i in range(4):
        base = 5 + i*4
        dx = i*.05
        points[base] = [x+dx,y+.15]
        points[base+1] = [x+dx,y+.09]
        points[base+3] = [x+dx,y if (i == 0 or palm) and not fist else y+.18]
    points[4] = [x-gap*.15,y]
    return {'side':side,'score':.98,'points':points}


def test_point_pinch_drag_release_is_one_shot():
    from python.air import Gestures
    g = Gestures()
    def feed(t, **kw):
        return g.update('select', [hand(**kw)], t, 640, 480)
    assert feed(0)['status'] == 'Pointing'
    assert not feed(.1,gap=.2).get('box')
    assert feed(.3,gap=.2)['box']
    assert feed(.5,x=.6,y=.55,gap=.42)['box']
    assert not feed(.7,x=.6,y=.55).get('selection')
    out = feed(.9,x=.6,y=.55)
    x,y,w,h = out['selection']
    assert x == pytest.approx(.25) and y == pytest.approx(.3)
    assert w > .25 and h > .19
    assert not feed(1.1).get('selection')


@pytest.mark.parametrize('disruption', [[],[hand(palm=True)],[hand(),hand(side='Left')],[hand(side='Left')]])
def test_cancel_never_commits(disruption):
    from python.air import Gestures
    g = Gestures()
    for i, hands in enumerate([[hand(gap=.1)],[hand(gap=.1)],disruption,[hand(x=.62,y=.55)],[hand(x=.62,y=.55)]]):
        assert not g.update('select',hands,i*.2,640,480).get('selection')


def test_noise_fist_and_stale_samples_do_not_select():
    from python.air import Gestures
    g = Gestures()
    for t, sample in [(0,hand(gap=.1)),(.08,hand()),(.16,hand(gap=.1,fist=True)),(.4,hand(gap=.1,fist=True)),(.6,hand(gap=.1)),(.8,hand(gap=.1)),(1.6,hand(x=.6,y=.5)),(1.8,hand(x=.6,y=.5))]:
        out = g.update('select',[sample],t,640,480)
        assert not out.get('selection')
        if t <= .4:
            assert not out.get('box')


def test_real_task_when_installed():
    pytest.importorskip('mediapipe')
    if not Path('models/hand_landmarker.task').is_file():
        pytest.skip('optional AIR weights')
    from python.air import Hands
    import cv2
    with Hands() as model:
        assert not model.detect(np.zeros((240,320,3),np.uint8), 1.)
        if os.getenv('AIR_FIXTURES'):
            for i, (name,count) in enumerate([('pointing_up',1),('right_hands',2)]):
                image = cv2.imread(str(Path(os.environ['AIR_FIXTURES'])/(name+'.jpg')))
                result = model.detect(image, 2.+i)
                assert len(result) == count
                assert all(len(h['points'])==21 and h['side']=='Right' for h in result)
