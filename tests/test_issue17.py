"""Issue 17: "extract a specific video" menu paths must not pass directory=None or crash on a bad path."""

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

SOURCE = Path(__file__).resolve().parents[1] / "Model" / "Test"


def load_file(name, filename):
    spec = importlib.util.spec_from_file_location(name, SOURCE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_utilities():
    """Real Utilities, with cv2 and MediaPipe stubbed out."""
    stubs = {"cv2": MagicMock(), "MediapipeHolistic": types.SimpleNamespace(MediapipeHolistic=MagicMock())}
    with patch.dict(sys.modules, stubs):
        return load_file("utilities_issue17", "Utilities.py")


class TestAppMenus(unittest.TestCase):
    """The two menu entries from the issue: Extract -> 1/2 and Batch -> 1."""

    @classmethod
    def setUpClass(cls):
        cls.processor_class = MagicMock()
        stubs = {
            "Strings": load_file("Strings", "Strings.py"),
            "Utilities": types.SimpleNamespace(Utilities=types.SimpleNamespace(setup_logging=MagicMock)),
            "CreateProjectDirsCommand": types.SimpleNamespace(CreateProjectDirsCommand=MagicMock()),
            "DataLabelling": types.SimpleNamespace(DataLabelling=MagicMock()),
            "RealtimePrediction": types.SimpleNamespace(RealtimeDetection=MagicMock()),
            "TrainingLSTM": types.SimpleNamespace(TrainingLSTM=MagicMock()),
            "VideoBatchProcessor": types.SimpleNamespace(VideoBatchProcessor=cls.processor_class),
        }
        with patch.dict(sys.modules, stubs):
            cls.app = load_file("app_issue17", "App.py")

    def setUp(self):
        self.processor_class.reset_mock(side_effect=True, return_value=True)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ctx = self.app.Context(video_paths=self.temp.name, mp_path="mp")

    def run_menu(self, command, *keys):
        out = StringIO()
        with patch("builtins.input", side_effect=keys), redirect_stdout(out):
            result = command(self.ctx)
        self.assertTrue(result, "sub-menu must return to the main menu, not exit the program")
        return out.getvalue()

    def directory_passed(self):
        return self.processor_class.call_args.kwargs["directory"]

    def test_specific_video_with_empty_path_shows_message(self):
        out = self.run_menu(self.app.cmd_extract_data_from_videos, "0.5", "1", "")
        self.assertIn("Ruta no valida", out)
        self.processor_class.assert_not_called()

    def test_specific_video_with_missing_path_shows_message(self):
        missing = str(Path(self.temp.name) / "nope.mp4")
        out = self.run_menu(self.app.cmd_extract_data_from_videos, "0.5", "1", missing)
        self.assertIn("Ruta no valida", out)
        self.processor_class.assert_not_called()

    def test_specific_video_uses_typed_path(self):
        video = Path(self.temp.name) / "hola.mp4"
        video.touch()
        # Windows "Copy as path" wraps the path in quotes
        self.run_menu(self.app.cmd_extract_data_from_videos, "0.5", "1", f'"{video}"')
        self.assertEqual(self.directory_passed(), str(video))
        self.processor_class.return_value.extract_single_path.assert_called_once()

    def test_specific_video_error_is_reported_not_raised(self):
        video = Path(self.temp.name) / "hola.mp4"
        video.touch()
        self.processor_class.return_value.extract_single_path.side_effect = OSError("disk")
        out = self.run_menu(self.app.cmd_extract_data_from_videos, "0.5", "1", str(video))
        self.assertIn("Error al procesar el video específico: disk", out)

    def test_extract_all_uses_configured_folder(self):
        self.run_menu(self.app.cmd_extract_data_from_videos, "0.5", "2")
        self.assertEqual(self.directory_passed(), self.ctx.video_paths)

    def test_extract_all_error_is_reported_not_raised(self):
        self.processor_class.return_value.extract_parent_path.side_effect = FileNotFoundError("gone")
        out = self.run_menu(self.app.cmd_extract_data_from_videos, "0.5", "2")
        self.assertIn("Error al procesar los videos en lote: gone", out)

    def test_batch_uses_configured_folder(self):
        self.run_menu(self.app.cmd_process_video_batch, "0.5", "1")
        self.assertIsNotNone(self.directory_passed())
        self.assertEqual(self.directory_passed(), self.ctx.video_paths)
        self.processor_class.return_value.train.assert_called_once()

    def test_batch_error_is_reported_not_raised(self):
        self.processor_class.return_value.train.side_effect = TypeError("bad")
        out = self.run_menu(self.app.cmd_process_video_batch, "0.5", "1")
        self.assertIn("Error al procesar los videos en lote: bad", out)

    def test_invalid_sub_menu_key_returns_to_main_menu(self):
        for command in (self.app.cmd_extract_data_from_videos, self.app.cmd_process_video_batch):
            with self.subTest(command=command.__name__):
                out = self.run_menu(command, "0.5", "9")
                self.assertIn("Opción no válida", out)
                self.processor_class.assert_not_called()


class TestGetVideoPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.utilities = load_utilities().Utilities

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_single_video_file_is_returned_as_list(self):
        video = self.root / "hola.MOV"
        video.touch()
        self.assertEqual(self.utilities.get_video_paths(video), [str(video)])

    def test_single_non_video_file_gives_empty_list(self):
        text = self.root / "notes.txt"
        text.touch()
        self.assertEqual(self.utilities.get_video_paths(text), [])

    def test_folder_returns_only_videos(self):
        for name in ("a.mp4", "b.avi", "c.txt"):
            (self.root / name).touch()
        found = sorted(Path(p).name for p in self.utilities.get_video_paths(self.root))
        self.assertEqual(found, ["a.mp4", "b.avi"])


class TestExtractSinglePath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extractor_class = MagicMock()
        utilities = load_utilities()
        stubs = {
            "Utilities": utilities,
            "DataExtraction": types.SimpleNamespace(DataExtractor=cls.extractor_class),
        }
        with patch.dict(sys.modules, stubs):
            cls.module = load_file("video_batch_processor_issue17", "VideoBatchProcessor.py")

    def setUp(self):
        self.extractor_class.reset_mock()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def extract(self, directory):
        with patch.object(self.module.Utilities, "setup_logging", return_value=MagicMock(spec=logging.Logger)):
            processor = self.module.VideoBatchProcessor(directory, 1, ["HOLA"], 30, 0.5, "mp")
        out = StringIO()
        with redirect_stdout(out):
            processor.extract_single_path()
        return out.getvalue()

    def test_folder_without_videos_exits_early(self):
        out = self.extract(self.root)
        self.assertIn("No se encontraron videos", out)
        self.extractor_class.return_value.process_video.assert_not_called()

    def test_single_file_is_processed_once(self):
        video = self.root / "hola.mp4"
        video.touch()
        self.extract(str(video))
        process = self.extractor_class.return_value.process_video
        process.assert_called_once()
        self.assertEqual(process.call_args.args[0], str(video))


if __name__ == "__main__":
    unittest.main()
