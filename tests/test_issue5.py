"""Issue 5: a workspace's config.json defines the experiment (signs, paths, parameters)."""

import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from test_issue17 import load_file


def load_app():
    stubs = {
        "Strings": load_file("Strings", "Strings.py"),
        "Utilities": types.SimpleNamespace(Utilities=types.SimpleNamespace(setup_logging=MagicMock)),
        "CreateProjectDirsCommand": types.SimpleNamespace(CreateProjectDirsCommand=MagicMock()),
        "DataLabelling": types.SimpleNamespace(DataLabelling=MagicMock()),
        "RealtimePrediction": types.SimpleNamespace(RealtimeDetection=MagicMock()),
        "TrainingLSTM": types.SimpleNamespace(TrainingLSTM=MagicMock()),
        "VideoBatchProcessor": types.SimpleNamespace(VideoBatchProcessor=MagicMock()),
    }
    with patch.dict(sys.modules, stubs):
        return load_file("app_issue5", "App.py")


class TestWorkspaceConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = load_app()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ws = Path(self.temp.name).resolve()

    def load(self, config):
        (self.ws / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return self.app.load_workspace(self.ws)

    def test_full_config_fills_context(self):
        ctx = self.load(
            {
                "project": {"name": "Big library"},
                "experiment": {"name": "greetings", "selected_actions": ["hello", "THANKS"]},
                "paths": {
                    "raw_video_dir": "Videos",
                    "processed_data_dir": "MP_Greetings_60",
                    "output_model_filename": "g.keras",
                },
                "parameters": {"sequences_per_action": 50, "frames_per_sequence": 60, "detection_confidence": 0.5},
                "training": {"epochs": 300},
            }
        )
        self.assertEqual(Path(ctx.model_path), self.ws / "g.keras")
        self.assertEqual(ctx.epochs, 300)
        self.assertEqual(ctx.signs, ["HELLO", "THANKS"])
        self.assertEqual((ctx.repetitions, ctx.frames, ctx.confidence), (50, 60, 0.5))
        self.assertEqual(Path(ctx.video_paths), self.ws / "Videos")
        self.assertEqual(Path(ctx.mp_path), self.ws / "MP_Greetings_60")
        self.assertEqual(ctx.workspace_path, self.ws)

    def test_empty_config_keeps_defaults_inside_workspace(self):
        ctx = self.load({})
        self.assertEqual(ctx.signs, list(self.app.Context.DEFAULT_SIGNS))
        self.assertEqual(ctx.frames, self.app.Context.DEFAULT_FRAMES)
        self.assertEqual(Path(ctx.video_paths), self.ws / "Test_Videos")
        self.assertEqual(Path(ctx.mp_path), self.ws / "MP_Data")
        self.assertEqual(Path(ctx.model_path), self.ws / "action_recognition_model.keras")
        self.assertEqual(ctx.epochs, self.app.Context.DEFAULT_EPOCHS)

    def test_bad_configs_are_rejected(self):
        bad = [
            {"experiment": {"selected_actions": []}},
            {"experiment": {"selected_actions": "HELLO"}},
            {"parameters": {"frames_per_sequence": 0}},
            {"parameters": {"sequences_per_action": "100"}},
            {"parameters": {"detection_confidence": 2}},
            {"training": {"epochs": -1}},
            {"paths": {"output_model_filename": "model.h5"}},
        ]
        for config in bad:
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.load(config)

    def test_missing_or_broken_config_file(self):
        with self.assertRaises(ValueError):
            self.app.load_workspace(self.ws)
        (self.ws / "config.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.app.load_workspace(self.ws)


class TestWelcomeMessage(unittest.TestCase):
    def test_app_start_shows_the_website(self):
        app = load_app()
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "config.json").write_text("{}", encoding="utf-8")
            output = io.StringIO()
            with (
                patch.object(sys, "argv", ["App.py", "--workspace", temp]),
                patch("builtins.input", return_value="8"),  # Salir
                contextlib.redirect_stdout(output),
            ):
                app.main()
        self.assertIn("https://lealecr.com/", output.getvalue())


class TestSelectedActionsFilter(unittest.TestCase):
    def test_only_selected_action_folders_are_returned(self):
        from test_issue17 import load_utilities

        utilities = load_utilities().Utilities
        with tempfile.TemporaryDirectory() as temp:
            for sign in ("HELLO", "Thanks", "JUMP"):
                (Path(temp) / sign).mkdir()
                (Path(temp) / sign / "a.mp4").touch()
            self.assertEqual(set(utilities.get_video_by_action(temp, actions=["hello", "THANKS"])), {"HELLO", "THANKS"})
            self.assertEqual(set(utilities.get_video_by_action(temp)), {"HELLO", "THANKS", "JUMP"})

    def test_selected_sign_without_videos_is_warned(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from test_issue17 import load_utilities

        real = load_utilities().Utilities
        stubs = {
            "DataExtraction": types.SimpleNamespace(DataExtractor=MagicMock()),
            "Utilities": types.SimpleNamespace(
                Utilities=types.SimpleNamespace(get_video_by_action=real.get_video_by_action, setup_logging=MagicMock)
            ),
        }
        with patch.dict(sys.modules, stubs):
            vbp = load_file("vbp_issue5", "VideoBatchProcessor.py")
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "HELLO").mkdir()
            (Path(temp) / "HELLO" / "a.mp4").touch()
            processor = vbp.VideoBatchProcessor(temp, 1, ["HELLO", "BYE"], 30, 0.5, "mp")
            out = StringIO()
            with redirect_stdout(out):
                videos = processor._videos_by_action()
        self.assertEqual(set(videos), {"HELLO"})
        self.assertIn("BYE", out.getvalue())
        self.assertNotIn("HELLO", out.getvalue().split("para:")[1])


if __name__ == "__main__":
    unittest.main()
