import unittest
import json
import cv2
from pathlib import Path
from types import SimpleNamespace
import time
import tempfile
from urllib.request import urlopen
from unittest.mock import patch

import numpy as np

from python.detection_pipeline import Mode, run_preview
from python.web_preview import WebPreview


class WebPreviewTests(unittest.TestCase):
    def test_frame_and_metadata_share_one_sequence(self):
        preview = WebPreview()
        try:
            url = preview.url.replace('preview.mjpg', 'frame')
            for sequence in (1, 2):
                preview.publish(np.full((24, 32, 3), sequence * 75, np.uint8), {'id': sequence})
                with urlopen(f'{url}?after={sequence-1}', timeout=2) as response:
                    self.assertEqual(json.loads(response.readline()), [sequence, {'id': sequence}])
                    image = cv2.imdecode(np.frombuffer(response.read(), np.uint8), 1)
                    self.assertEqual(image.mean(), sequence * 75)
        finally:
            preview.close()

    def test_streams_camera_frames_as_mjpeg(self):
        preview = WebPreview()
        try:
            with urlopen(preview.url, timeout=2.0) as response:
                preview.publish(np.zeros((48, 64, 3), dtype=np.uint8))
                self.assertEqual(
                    response.headers.get_content_type(),
                    "multipart/x-mixed-replace",
                )
                self.assertEqual(response.readline(), b"--frame\r\n")
        finally:
            preview.close()

    def test_waiting_frame_keeps_last_camera_frame_dimensions(self):
        class StopPreview(Exception):
            pass

        class FakePreview:
            url = "http://127.0.0.1:1234/preview.mjpg"

            def __init__(self):
                self.frame_shapes = []

            def publish(self, frame, metadata=None):
                if not self.frame_shapes:
                    assert not frame.any(), 'Browser labels must not be baked into camera pixels'
                    assert metadata['boxes'][0]['bbox'] == [20, 30, 40, 50]
                    assert metadata['boxes'][0]['selected']
                    assert metadata['frame_id'] == 1
                    assert metadata['boxes'][0]['source'] == 'face'
                    assert metadata['events'] == []
                    assert 'roi' in metadata['modules']
                self.frame_shapes.append(frame.shape[:2])

            def close(self):
                pass

        class FakeStream:
            stats = SimpleNamespace(
                reconnects=0,
                invalid_frames=0,
                dropped_frames=0,
                decoded_frames=1,
            )

            def __init__(self):
                self.read_count = 0

            def start(self):
                pass

            def stop(self):
                pass

            def read_latest(self, **kwargs):
                self.read_count += 1
                if self.read_count == 1:
                    return SimpleNamespace(
                        image=np.zeros((240, 320, 3), dtype=np.uint8),
                        sequence=1,
                        captured_at=time.monotonic(),
                    )
                if self.read_count in (2, 3):
                    clock[0] += 0.1 if self.read_count == 2 else 0.7
                    return None
                raise StopPreview

        class FakePipeline:
            smoking_confidence = 0.55
            smoking_model = None
            last_smoking_result = None
            face_detector = SimpleNamespace(backend="haar")

            def set_smoking_confidence(self, confidence):
                pass

            def configure_smoking(self, **kwargs):
                pass

            def track(self, frame, mode):
                from python.detection_types import Detection
                return [Detection('face', 0.91, (20, 30, 40, 50), track_id=1)]

        preview = FakePreview()
        clock = [100.0]
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch('python.detection_pipeline.time.monotonic', side_effect=lambda: clock[0]),
                patch("python.detection_pipeline.WebPreview", return_value=preview),
                patch("python.detection_pipeline.cv2.namedWindow") as named_window,
                patch("python.detection_pipeline.cv2.imshow") as imshow,
                patch("python.detection_pipeline.cv2.waitKey") as wait_key,
                patch("python.detection_pipeline.cv2.destroyAllWindows") as destroy,
                self.assertRaises(StopPreview),
            ):
                run_preview(
                    FakeStream(),
                    FakePipeline(),
                    mode=Mode.FACE,
                    snapshot_dir=Path(directory),
                    web_preview=True,
                )

        self.assertEqual(preview.frame_shapes, [(240, 320), (240, 320)])
        named_window.assert_not_called()
        imshow.assert_not_called()
        wait_key.assert_not_called()
        destroy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
