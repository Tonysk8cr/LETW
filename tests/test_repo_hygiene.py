"""Issues 15 and 16: no videos, models, logs or other generated binaries tracked by git.

Issue 4: code uses the backend-neutral Keras 3 API, never TensorFlow directly.
"""

import ast
import re
import shutil
import subprocess
import unittest
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"

VIDEO_SUFFIXES = {".mov", ".mp4", ".avi", ".mkv"}
BINARY_SUFFIXES = {".keras", ".h5", ".deb", ".npy", ".pdf", ".log"}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


@unittest.skipUnless(shutil.which("git") and (ROOT / ".git").exists(), "needs a git checkout")
class TestTrackedFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tracked = [PurePosixPath(p) for p in git("ls-files", "-z").split("\0") if p]

    def test_no_signer_videos_tracked(self):
        videos = [str(p) for p in self.tracked if p.suffix.lower() in VIDEO_SUFFIXES]
        self.assertEqual(videos, [], "signer videos are personal data and must not be in git")

    def test_no_generated_binaries_tracked(self):
        binaries = [str(p) for p in self.tracked if p.suffix.lower() in BINARY_SUFFIXES]
        self.assertEqual(binaries, [])

    def test_no_training_logs_tracked(self):
        logs = [str(p) for p in self.tracked if {"Logs", "mlruns", "runs"} & set(p.parts)]
        self.assertEqual(logs, [])

    def test_generated_files_are_ignored(self):
        # --no-index: check the rules even for paths that do not exist
        samples = [
            "action_recognition_model.keras",
            "Model/action_recognition_model.keras",
            "model.h5",
            "cuda-keyring_1.1-1_all.deb",
            "Logs/train/events.out",
            "Model/Logs/x",
            "Model/Test/Logs/x",
            "mlruns/0/meta.yaml",
            "runs/1/x",
            "Model/Test/MP_Data/HOLA/0/0.npy",
            "VIDS/NOTA(YO).MOV",
            "Model/Test/Test_Videos/hola.mp4",
            "Model/Test/Unedited_videos/hola.mp4",
            "app.log",
            "Model/Test/app.log",
            "workspace/Test_Videos/HOLA/hola.mp4",
            "workspace/MP_Data/HOLA/0/0.npy",
            "workspace/action_recognition_model.labels.json",
            "workspace/config.json",
            "Model/Test/MP_Data_30/HOLA/0/source.json",
            "Model/Test/g.splits.json",
            "Model/Test/g.metrics.json",
        ]
        for path in samples:
            with self.subTest(path=path):
                result = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT)
                self.assertEqual(result.returncode, 0, f"{path} is not ignored")

    def test_gitignore_has_no_absolute_windows_path(self):
        lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        bad = [line for line in lines if re.match(r"\s*[A-Za-z]:[\\/]", line)]  # e.g. C:\Users\...
        self.assertEqual(bad, [])


class TestKeras3Imports(unittest.TestCase):
    """Issue 4: importing from tensorflow ties the model to one backend."""

    def imports(self, path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                yield from (alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                yield node.module

    def test_no_tensorflow_imports(self):
        for path in SOURCE.glob("*.py"):
            with self.subTest(file=path.name):
                tf = [m for m in self.imports(path) if m.split(".")[0] == "tensorflow"]
                self.assertEqual(tf, [])

    def test_keras_imports_come_from_keras(self):
        self.assertIn("keras.optimizers", set(self.imports(SOURCE / "TrainingLSTM.py")))
        self.assertIn("keras.utils", set(self.imports(SOURCE / "DataLabelling.py")))


if __name__ == "__main__":
    unittest.main()
