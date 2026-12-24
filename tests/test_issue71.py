"""Issue 71: a workspace cannot act outside its folder, recognized signs stay out of the log, and CI enforces Ruff."""

import json
import logging
import re
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from test_issue5 import load_app
from test_issue21 import load_realtime

ROOT = Path(__file__).resolve().parents[1]


class TestUntrustedConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = load_app()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.ws = self.root / "ws"
        self.ws.mkdir()
        (self.root / "outside").mkdir()
        (self.root / "outside" / "0.npy").touch()

    def load(self, config):
        (self.ws / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return self.app.load_workspace(self.ws)

    def assert_rejected(self, config, field):
        with self.assertRaisesRegex(ValueError, re.escape(field)):
            self.load(config)
        files = {p.relative_to(self.root).as_posix() for p in self.root.rglob("*")}
        self.assertEqual(files, {"ws", "ws/config.json", "outside", "outside/0.npy"})

    def test_paths_outside_the_workspace_are_rejected(self):
        outside = (
            "../outside",
            "..\\outside",
            "a/../../outside",
            str(self.root / "outside"),
            "/outside",
            "C:\\outside",
            "C:outside",
            "\\\\server\\share",
            "//server/share",
        )
        for field, suffix in (("raw_video_dir", ""), ("processed_data_dir", ""), ("output_model_filename", "/m.keras")):
            for value in outside:
                with self.subTest(field=field, value=value):
                    self.assert_rejected({"paths": {field: value + suffix}}, f"paths.{field}")

    def test_link_that_leaves_the_workspace_is_rejected(self):
        if sys.platform == "win32":
            import _winapi

            _winapi.CreateJunction(str(self.root / "outside"), str(self.ws / "link"))  # needs no admin rights
        else:
            (self.ws / "link").symlink_to(self.root / "outside")
        with self.assertRaisesRegex(ValueError, "paths.processed_data_dir"):
            self.load({"paths": {"processed_data_dir": "link"}})

    def test_subfolders_inside_the_workspace_are_accepted(self):
        ctx = self.load({"paths": {"processed_data_dir": "data/mp", "output_model_filename": "models/m.keras"}})
        self.assertEqual(Path(ctx.mp_path), self.ws / "data" / "mp")
        self.assertEqual(Path(ctx.model_path), self.ws / "models" / "m.keras")

    def test_signs_that_are_not_folder_names_are_rejected(self):
        for sign in ("..", ".", " .. ", "...", "../HOLA", "A/B", "A\\B", "/HOLA", "C:HOLA", "\\\\server\\share"):
            with self.subTest(sign=sign):
                self.assert_rejected(
                    {"experiment": {"selected_actions": ["HOLA", sign]}}, "experiment.selected_actions"
                )

    def test_wrong_types_give_a_configuration_error(self):
        for value in ([], None, "x", 1):
            with self.subTest(section="config.json", value=value):
                self.assert_rejected(value, "config.json")
            for section in ("project", "experiment", "paths", "parameters", "training"):
                with self.subTest(section=section, value=value):
                    self.assert_rejected({section: value}, section)
        for field in ("raw_video_dir", "processed_data_dir", "output_model_filename"):
            for value in ([], None, 1):
                with self.subTest(field=field, value=value):
                    self.assert_rejected({"paths": {field: value}}, f"paths.{field}")

    def test_booleans_are_not_numbers(self):
        for section, field in (
            ("parameters", "frames_per_sequence"),
            ("parameters", "detection_confidence"),
            ("training", "epochs"),
        ):
            with self.subTest(field=field):
                self.assert_rejected({section: {field: True}}, f"{section}.{field}")


class TestDetectionLog(unittest.TestCase):
    def test_recognized_signs_are_shown_but_not_logged(self):
        module = load_realtime()
        frame = np.zeros((4, 4, 3))
        module.cv2.VideoCapture.return_value.isOpened.return_value = True
        module.cv2.VideoCapture.return_value.read.side_effect = [(True, frame)] * 12 + [(False, None)]
        module.cv2.waitKey.return_value = 0
        holistic = module.MediapipeHolistic.return_value.__enter__.return_value
        holistic.process_frame.return_value = (frame, np.zeros(3), True)
        module.load_model = MagicMock(
            return_value=types.SimpleNamespace(
                output_shape=(None, 2),
                input_shape=(None, 1, 3),
                summary=lambda: "",
                predict=lambda _: np.array([[0.9, 0.1]]),
            )
        )

        log, screen = StringIO(), StringIO()
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "g.keras"
            model_path.touch()
            labels = {"signs": ["HOLA", "ADIOS"], "frames": 1, "feature_dim": 3}
            model_path.with_suffix(".labels.json").write_text(json.dumps(labels), encoding="utf-8")
            detector = module.RealtimeDetection(confidence=0.5, model_path=model_path)
            detector.logger = logging.Logger("issue71")
            detector.logger.addHandler(logging.StreamHandler(log))
            with redirect_stdout(screen):
                sentence = detector.real_time_detection()

        self.assertEqual(sentence, ["HOLA"])
        self.assertIn("Añadiendo signo: HOLA", screen.getvalue())
        self.assertNotIn("HOLA", log.getvalue())


class TestCIWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ci = (ROOT / ".github" / "workflows" / "python-ci.yml").read_text(encoding="utf-8")

    def test_only_main_and_python_312(self):
        self.assertNotIn("Dev", self.ci)
        self.assertEqual(set(re.findall(r"\b3\.\d+\b", self.ci)), {"3.12"})

    def test_ruff_blocks_with_the_pre_commit_version(self):
        hooks = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
        version = re.search(r"ruff-pre-commit.*?rev: v([\d.]+)", hooks, re.DOTALL).group(1)
        for command in ("check", "format --check"):
            self.assertRegex(self.ci, rf"(?m)run: uvx ruff@{re.escape(version)} {command} \.$")

    def test_token_actions_and_lockfile_are_restricted(self):
        self.assertRegex(self.ci, r"(?m)^permissions:\n  contents: read$")
        for action in re.findall(r"uses: (\S+)", self.ci):
            self.assertRegex(action, r"@[0-9a-f]{40}$")
        self.assertNotRegex(self.ci, r"uv sync(?! --locked)")


if __name__ == "__main__":
    unittest.main()
