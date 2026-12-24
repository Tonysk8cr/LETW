"""Exercise extraction scheduling without a camera or a MediaPipe model."""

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


class TestDataExtractor(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cv2 = MagicMock()
        self.holistic = MagicMock()
        self.holistic.return_value.__enter__.return_value.process_frame.return_value = (
            np.zeros((2, 2, 3)),
            np.array([1.0, 2.0]),
            True,
        )
        modules = {
            "cv2": self.cv2,
            "MediapipeHolistic": types.SimpleNamespace(MediapipeHolistic=self.holistic),
        }
        source = Path(__file__).resolve().parents[1] / "src"
        with patch.dict(sys.modules, modules):
            utility_spec = importlib.util.spec_from_file_location("Utilities", source / "Utilities.py")
            utilities = importlib.util.module_from_spec(utility_spec)
            utility_spec.loader.exec_module(utilities)
            sys.modules["Utilities"] = utilities
            spec = importlib.util.spec_from_file_location("data_extraction_under_test", source / "DataExtraction.py")
            self.module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.module)
        self.logger = MagicMock(spec=logging.Logger)
        self.capture = self.cv2.VideoCapture.return_value
        self.capture.isOpened.return_value = True
        self.capture.get.return_value = 2
        self.capture.read.return_value = (True, np.zeros((2, 2, 3)))

    def extract(self, path, repetitions, frames=2):
        with patch.object(self.module.Utilities, "setup_logging", return_value=self.logger):
            extractor = self.module.DataExtractor(repetitions, frames, ["HELLO"], self.root / "output")
        extractor.logger = self.logger
        output = StringIO()
        with patch.object(self.module.time, "sleep"), redirect_stdout(output):
            extractor.process_video(path, confidence=0.5)
        return output.getvalue()

    def test_single_file_repeats_without_index_error(self):
        for repetitions in (1, 3):
            with self.subTest(repetitions=repetitions):
                self.cv2.reset_mock()
                video = self.root / "hello.mp4"
                self.extract(video, repetitions)
                self.assertEqual(self.cv2.VideoCapture.call_count, repetitions)
                for call in self.cv2.VideoCapture.call_args_list:
                    self.assertEqual(call.args, (str(video),))
                self.assertEqual(self.capture.release.call_count, repetitions)
                for sequence in range(repetitions):
                    for frame in range(2):
                        saved = self.root / "output" / "HELLO" / str(sequence) / f"{frame}.npy"
                        np.testing.assert_array_equal(np.load(saved), [1.0, 2.0])

    def test_directory_still_cycles_available_videos(self):
        directory = self.root / "hello"
        directory.mkdir()
        videos = [str(directory / "first.mp4"), str(directory / "second.mp4")]
        with patch.object(self.module.Utilities, "get_video_paths", return_value=videos):
            self.extract(directory, repetitions=3)
        self.assertEqual([call.args[0] for call in self.cv2.VideoCapture.call_args_list], [*videos, videos[0]])

    def test_frames_are_not_mirrored(self):
        """Live detection does not mirror the webcam, so training frames must reach MediaPipe as they were read."""
        directory = self.root / "hello"
        directory.mkdir()
        read_frame = self.capture.read.return_value[1]
        process_frame = self.holistic.return_value.__enter__.return_value.process_frame
        with patch.object(self.module.Utilities, "get_video_paths", return_value=[str(directory / "a.mp4")]):
            for path in (directory, self.root / "hello.mp4"):
                with self.subTest(path=path.name):
                    process_frame.reset_mock()
                    self.extract(path, repetitions=2)
                    self.assertEqual(process_frame.call_count, 4)
                    for call in process_frame.call_args_list:
                        self.assertIs(call.args[0], read_frame)

    def test_no_module_mirrors_frames(self):
        for path in (Path(__file__).resolve().parents[1] / "src").glob("*.py"):
            with self.subTest(file=path.name):
                self.assertNotIn("cv2.flip", path.read_text(encoding="utf-8"))

    def test_short_video_warning_reports_requested_frame_count(self):
        output = self.extract(self.root / "hello.mp4", repetitions=1, frames=5)
        self.assertIn("menos que los 5 necesarios", output)
        self.logger.warning.assert_called_once()
        self.assertIn("menos que los 5 necesarios", self.logger.warning.call_args.args[0])


class TestVideoReview(unittest.TestCase):
    """Menu option 4 saves nothing, so analysing the same video more than once is wasted time."""

    def test_each_video_is_analysed_once(self):
        utilities = MagicMock()
        utilities.get_video_by_action.return_value = {"HELLO": ["a.mp4", "b.mp4"], "BYE": ["c.mp4"]}
        utilities.get_last_successful_keypoints.side_effect = [([1.0], True), (None, False), ([1.0], True)]
        stubs = {
            "DataExtraction": types.SimpleNamespace(DataExtractor=MagicMock()),
            "Utilities": types.SimpleNamespace(Utilities=utilities),
        }
        source = Path(__file__).resolve().parents[1] / "src" / "VideoBatchProcessor.py"
        with patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location("batch_processor_under_test", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        processor = module.VideoBatchProcessor("videos", 100, ["HELLO", "BYE"], 30, 0.5, "mp")
        output = StringIO()
        with redirect_stdout(output):
            processor.train()
        analysed = [call.args[0] for call in utilities.get_last_successful_keypoints.call_args_list]
        self.assertEqual(analysed, ["a.mp4", "b.mp4", "c.mp4"])
        self.assertIn("Procesados: 3 videos", output.getvalue())


if __name__ == "__main__":
    unittest.main()
