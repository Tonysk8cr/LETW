"""Issue 19: frames without detection must not leave holes or stale files that break labelling."""

import importlib.util
import logging
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "Model" / "Test"
KEYPOINTS = 1662


def load(name, filename, modules):
    with patch.dict(sys.modules, modules):
        utility_spec = importlib.util.spec_from_file_location("Utilities", SOURCE / "Utilities.py")
        utilities = importlib.util.module_from_spec(utility_spec)
        utility_spec.loader.exec_module(utilities)
        sys.modules["Utilities"] = utilities
        spec = importlib.util.spec_from_file_location(name, SOURCE / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class TestExtraction(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "MP_Data"
        self.cv2 = MagicMock()
        self.holistic = MagicMock()
        self.module = load(
            "data_extraction_issue19",
            "DataExtraction.py",
            {"cv2": self.cv2, "MediapipeHolistic": types.SimpleNamespace(MediapipeHolistic=self.holistic)},
        )
        self.capture = self.cv2.VideoCapture.return_value
        self.capture.isOpened.return_value = True
        self.capture.get.return_value = 10
        self.capture.read.return_value = (True, np.zeros((2, 2, 3)))
        self.logger = MagicMock(spec=logging.Logger)

    def detections(self, *flags):
        """Each flag is one frame: True = MediaPipe found landmarks, False = nothing detected."""
        results = [
            (np.zeros((2, 2, 3)), np.ones(KEYPOINTS) if ok else np.zeros(KEYPOINTS), ok) for ok in flags
        ]
        self.holistic.return_value.__enter__.return_value.process_frame.side_effect = results

    def extract(self, repetitions=1, frames=3):
        with patch.object(self.module.Utilities, "setup_logging", return_value=self.logger):
            extractor = self.module.DataExtractor(repetitions, frames, ["HOLA"], self.out)
        with patch.object(self.module.time, "sleep"), redirect_stdout(StringIO()):
            extractor.process_video(self.root / "hola.mp4", confidence=0.5)

    def frame(self, seq, i):
        return self.out / "HOLA" / str(seq) / f"{i}.npy"

    def test_frame_without_detection_is_saved_as_zeros(self):
        self.detections(True, False, *[True] * 8)
        self.extract(frames=10)
        self.assertTrue(self.frame(0, 1).exists(), "frame with no detection was not saved")
        np.testing.assert_array_equal(np.load(self.frame(0, 1)), np.zeros(KEYPOINTS))

    def test_unreadable_frame_is_saved_as_zeros(self):
        self.detections(*[True] * 9)
        ok = (True, np.zeros((2, 2, 3)))
        self.capture.read.side_effect = [ok, (False, None), *[ok] * 8]
        self.extract(frames=10)
        np.testing.assert_array_equal(np.load(self.frame(0, 1)), np.zeros(KEYPOINTS))

    def test_every_frame_file_exists(self):
        self.detections(*([False] + [True] * 9) * 2)  # 10% empty: kept
        self.extract(repetitions=2, frames=10)
        for seq in range(2):
            for i in range(10):
                self.assertTrue(self.frame(seq, i).exists(), f"missing {seq}/{i}.npy")

    def test_mostly_empty_sequence_is_dropped_and_summarised(self):
        self.detections(*[True] * 10, *[False] * 4, *[True] * 6)  # seq 0 clean, seq 1 40% empty
        self.extract(repetitions=2, frames=10)
        self.assertTrue((self.out / "HOLA" / "0").exists())
        seq1 = self.out / "HOLA" / "1"
        self.assertTrue(seq1.is_dir(), "folder must be kept")
        self.assertEqual(list(seq1.glob("*.npy")), [], "40% empty sequence was not dropped")
        summary = [c.args[0] for c in self.logger.info.call_args_list if "Resumen" in str(c.args[0])]
        self.assertEqual(len(summary), 1)
        self.assertIn("1 secuencias guardadas", summary[0])
        self.assertIn("1 descartadas", summary[0])

    def test_stale_frame_from_earlier_run_is_removed(self):
        stale = self.out / "HOLA" / "0" / "7.npy"  # e.g. left by an earlier run with more frames
        stale.parent.mkdir(parents=True)
        np.save(stale, np.full(KEYPOINTS, 9.0))
        self.detections(True, True, True)
        self.extract()
        self.assertFalse(stale.exists(), "stale file from earlier run survived")
        self.assertTrue(stale.parent.is_dir(), "folder must be kept")

    def test_stale_sequence_is_removed_when_video_fails_to_open(self):
        self.detections(*[True] * 6)
        self.extract(repetitions=2)
        self.capture.isOpened.side_effect = [True, False]  # second sequence can't be produced
        self.detections(True, True, True)
        self.extract(repetitions=2)
        seq1 = self.out / "HOLA" / "1"
        self.assertTrue(seq1.is_dir(), "folder must be kept")
        self.assertEqual(list(seq1.glob("*.npy")), [], "sequence 1 still holds data from the earlier run")


class TestLabelling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # load once: TensorFlow (via keras) crashes if initialised twice in one process
        stubs = {"cv2": MagicMock(), "MediapipeHolistic": types.SimpleNamespace(MediapipeHolistic=MagicMock())}
        cls.module = load("data_labelling_issue19", "DataLabelling.py", stubs)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)

    def write(self, sign, seq, frames=3):
        folder = self.out / sign / str(seq)
        folder.mkdir(parents=True)
        for i in range(frames):
            np.save(folder / f"{i}.npy", np.ones(KEYPOINTS))

    def label(self, signs, repetitions):
        with patch.object(self.module.Utilities, "setup_logging", return_value=MagicMock(spec=logging.Logger)):
            labeller = self.module.DataLabelling(repetitions, signs, 3, self.out)
        with redirect_stdout(StringIO()):
            return labeller.label_data()

    def test_missing_sequence_folder_is_skipped(self):
        self.write("HOLA", 0)
        x, _ = self.label(["HOLA", "ADIOS"], repetitions=2)
        self.assertEqual(x.shape, (1, 3, KEYPOINTS))

    def test_empty_sequence_folder_is_skipped(self):
        self.write("HOLA", 0)
        self.write("HOLA", 1, frames=0)  # folder kept after a dropped sequence
        x, _ = self.label(["HOLA"], repetitions=2)
        self.assertEqual(x.shape, (1, 3, KEYPOINTS))

    def test_missing_frame_inside_sequence_does_not_crash(self):
        self.write("HOLA", 0)
        self.write("HOLA", 1, frames=2)  # hole: 2.npy missing, as old extraction runs left it
        x, _ = self.label(["HOLA"], repetitions=2)
        self.assertEqual(x.shape[1:], (3, KEYPOINTS))

    def test_labels_keep_one_column_per_sign_when_last_sign_is_empty(self):
        self.write("HOLA", 0)
        _, y = self.label(["HOLA", "ADIOS"], repetitions=1)
        self.assertEqual(y.shape, (1, 2), "model output size would not match the number of signs")


if __name__ == "__main__":
    unittest.main()
