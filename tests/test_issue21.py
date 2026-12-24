"""Issue 21: the saved model carries its own labels; realtime detection uses them and refuses a mismatch."""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from test_issue20 import FakeSequential
from test_issue20 import load as load_training

SOURCE = Path(__file__).resolve().parents[1] / "Model" / "Test"


def load_realtime():
    stubs = {
        "cv2": MagicMock(),
        "keras": types.ModuleType("keras"),
        "keras.models": types.SimpleNamespace(load_model=MagicMock()),
        "MediapipeHolistic": types.SimpleNamespace(MediapipeHolistic=MagicMock()),
        "Utilities": types.SimpleNamespace(Utilities=types.SimpleNamespace(setup_logging=MagicMock)),
    }
    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("realtime_issue21", SOURCE / "RealtimePrediction.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class TestLabelsFile(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)

    def save_trained(self, signs):
        trainer = load_training().TrainingLSTM(signs, 1, 30, Path("."))
        trainer.labeller.split_data.return_value = ([[[0.0] * 1662] * 30], [0], ["t"], [0], [0], [[1, 0]])
        trainer.option1(MagicMock())
        cwd = os.getcwd()
        os.chdir(self.dir)
        try:
            trainer.option3()
        finally:
            os.chdir(cwd)
        return json.loads((self.dir / "labels.json").read_text(encoding="utf-8"))

    def test_save_writes_signs_in_order_with_shape(self):
        FakeSequential.fail_fit = False
        labels = self.save_trained(["HOLA", "ADIOS"])
        self.assertEqual(labels, {"signs": ["HOLA", "ADIOS"], "frames": 30, "feature_dim": 1662})

    def detector_for(self, output_size, input_shape, labels):
        (self.dir / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
        model = types.SimpleNamespace(output_shape=(None, output_size), input_shape=(None, *input_shape))
        detector = load_realtime().RealtimeDetection(confidence=0.5)
        detector.load_labels(model, self.dir / "labels.json")
        return detector

    def test_realtime_takes_signs_from_labels_file(self):
        labels = {"signs": ["ADIOS", "HOLA"], "frames": 30, "feature_dim": 1662}
        detector = self.detector_for(2, (30, 1662), labels)
        self.assertEqual(detector.signs, ["ADIOS", "HOLA"])
        self.assertEqual((detector.frames, detector.feature_dim), (30, 1662))

    def test_output_size_mismatch_fails(self):
        with self.assertRaises(ValueError):
            self.detector_for(3, (30, 1662), {"signs": ["A", "B"], "frames": 30, "feature_dim": 1662})

    def test_input_shape_mismatch_fails(self):
        with self.assertRaises(ValueError):
            self.detector_for(2, (20, 1662), {"signs": ["A", "B"], "frames": 30, "feature_dim": 1662})

    def test_missing_labels_file_fails(self):
        detector = load_realtime().RealtimeDetection(confidence=0.5)
        with self.assertRaises(FileNotFoundError):
            detector.load_labels(MagicMock(), self.dir / "labels.json")


if __name__ == "__main__":
    unittest.main()
