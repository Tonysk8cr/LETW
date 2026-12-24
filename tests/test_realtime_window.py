"""The webcam window opens and closes with "q" even while MediaPipe detects nobody."""

import json
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from test_issue21 import load_realtime


class TestWindowWithoutDetection(unittest.TestCase):
    def test_window_is_shown_and_q_closes_it(self):
        module = load_realtime()
        frame = np.zeros((4, 4, 3))
        capture = module.cv2.VideoCapture.return_value
        capture.isOpened.return_value = True
        capture.read.side_effect = [(True, frame)] * 5 + [(False, None)]
        module.cv2.waitKey.side_effect = [0, ord("q")]
        holistic = module.MediapipeHolistic.return_value.__enter__.return_value
        holistic.process_frame.return_value = (frame, np.zeros(3), False)
        predict = MagicMock()
        module.load_model = MagicMock(
            return_value=types.SimpleNamespace(
                output_shape=(None, 2), input_shape=(None, 1, 3), summary=lambda: "", predict=predict
            )
        )
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "g.keras"
            model_path.touch()
            labels = {"signs": ["HOLA", "ADIOS"], "frames": 1, "feature_dim": 3}
            model_path.with_suffix(".labels.json").write_text(json.dumps(labels), encoding="utf-8")
            with redirect_stdout(StringIO()):
                sentence = module.RealtimeDetection(confidence=0.5, model_path=model_path).real_time_detection()

        self.assertEqual(module.cv2.imshow.call_count, 2)
        self.assertEqual(capture.read.call_count, 2, "q did not stop detection")
        predict.assert_not_called()
        self.assertEqual(sentence, [])


if __name__ == "__main__":
    unittest.main()
