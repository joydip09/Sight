import numpy as np
import pytest
from python.config import load_config
from python.detection_pipeline import Detection, DetectionPipeline, Mode
from python.smoking_detector import SmokingStateController
from python.tracking import FaceTrackManager


def test_two_crossing_faces_keep_their_ids():
    tracker = FaceTrackManager(max_missed=2)
    positions = [(100, 300), (140, 260), (180, 220), (220, 180), (260, 140), (300, 100)]
    history = {}
    for left, right in positions:
        tracks = tracker.update([Detection('face', 0.9, (x - 20, 80, 40, 40)) for x in (left, right)])
        for track in tracks:
            history.setdefault(int(track.track_id), []).append(track.center[0])
    assert set(history) == {1, 2}
    assert len(history[1]) == len(history[2]) == len(positions)
    assert history[1][0] < history[1][-1]
    assert history[2][0] > history[2][-1]


def test_smoking_state_raises_and_clears_flag():
    transitions = []
    controller = SmokingStateController(
        min_hits=2, clear_after_frames=2, trigger_threshold=0.1, on_state_change=transitions.append,
    )
    assert not controller.update(7, object_score=0.8, now=1.0).smoking_flag
    assert controller.update(7, object_score=0.8, now=1.1).smoking_flag
    assert controller.update(7, None, now=1.2).smoking_flag
    assert not controller.update(7, None, now=1.3).smoking_flag
    assert transitions == [(7, False, True), (7, True, False)]


@pytest.mark.parametrize('yaml_text,message', [
    ('mode: unknown', 'mode'), ('models: []', 'models'),
    ('models:\n  smoking_confidence: 1.1', 'smoking_confidence'),
    ('mode: cup', 'mode'), ('mode: both', 'mode'),
    ('intervals:\n  face: 0', 'intervals.face'),
    ('stream:\n  url: file:///tmp/camera', 'stream.url'),
    ('stream:\n  index: -1', 'stream.index'),
    ('stream:\n  index: false', 'stream.index'),
    ('stream:\n  index: 1.5', 'stream.index'),
])
def test_config_rejects_invalid_values(tmp_path, yaml_text, message):
    path = tmp_path / 'config.yaml'
    path.write_text(yaml_text, encoding='utf-8')
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_pipeline_recovers_after_face_detector_exception():
    class FailingOnceFaceDetector:
        backend = 'test'
        calls = 0

        def detect(self, _frame):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError('temporary inference failure')
            return [Detection('face', 0.9, (40, 40, 50, 50))]

    detector = FailingOnceFaceDetector()
    pipeline = DetectionPipeline(face_detector=detector)
    frame = np.zeros((160, 200, 3), dtype=np.uint8)
    first_id = pipeline.track(frame, Mode.FACE)[0].track_id
    with pytest.warns(RuntimeWarning, match='Face detector failed'):
        during_failure = pipeline.track(frame, Mode.FACE)
    recovered = pipeline.track(frame, Mode.FACE)
    assert during_failure[0].track_id == first_id
    assert recovered[0].track_id == first_id
    assert detector.calls == 3
