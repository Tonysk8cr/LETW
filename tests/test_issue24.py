"""Issue 24: no source video or signer in two splits, and an evaluation report saved with the model."""

import json
import logging
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import sklearn.model_selection  # noqa: F401  # loaded before sys.modules is patched, so it is never loaded twice
from test_issue5 import load_app
from test_issue19 import load
from test_issue20 import load as load_training

SPLITS = ("train", "val", "test")


def fake_to_categorical(labels, num_classes):
    return np.eye(num_classes)[labels]


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)


class TestExtractionRecordsSource(TempDirTest):
    def setUp(self):
        super().setUp()
        self.cv2 = MagicMock()
        holistic = MagicMock()
        holistic.return_value.__enter__.return_value.process_frame.return_value = (None, np.ones(1662), True)
        self.module = load(
            "data_extraction_issue24",
            "DataExtraction.py",
            {"cv2": self.cv2, "MediapipeHolistic": types.SimpleNamespace(MediapipeHolistic=holistic)},
        )
        self.capture = self.cv2.VideoCapture.return_value
        self.capture.isOpened.return_value = True
        self.capture.get.return_value = 10
        self.capture.read.return_value = (True, np.zeros((2, 2, 3)))

    def extract(self, video):
        with patch.object(self.module.Utilities, "setup_logging", return_value=MagicMock(spec=logging.Logger)):
            extractor = self.module.DataExtractor(1, 2, ["HOLA"], self.root / "MP_Data")
        with patch.object(self.module.time, "sleep"), redirect_stdout(StringIO()):
            extractor.process_video(self.root / video, confidence=0.5)
        return self.root / "MP_Data" / "HOLA" / "0" / "source.json"

    def test_signer_comes_from_the_filename(self):
        cases = {
            "HOLA1(PA).mp4": "PA",
            "hola (yo).MOV": "YO",
            "HOLA3.mp4": None,
            "HOLA (1).mp4": None,  # Windows' name for a second copy, not a signer
        }
        for video, signer in cases.items():
            with self.subTest(video=video):
                source = json.loads(self.extract(video).read_text(encoding="utf-8"))
                self.assertEqual(source, {"source_video": video, "signer_id": signer})

    def test_dropped_sequence_keeps_no_stale_source(self):
        self.assertTrue(self.extract("HOLA1(PA).mp4").exists())
        self.capture.isOpened.return_value = False
        self.assertFalse(self.extract("HOLA2(YO).mp4").exists())


class TestGroupedSplit(TempDirTest):
    @classmethod
    def setUpClass(cls):
        stubs = {
            "cv2": MagicMock(),
            "MediapipeHolistic": types.SimpleNamespace(MediapipeHolistic=MagicMock()),
            "keras": types.ModuleType("keras"),
            "keras.utils": types.SimpleNamespace(to_categorical=fake_to_categorical),
        }
        cls.module = load("data_labelling_issue24", "DataLabelling.py", stubs)

    def split(self, videos, copies=4):
        """videos: {sign: [(source_video, signer_id), ...]}; each video is repeated, as extraction does."""
        for sign, sources in videos.items():
            for seq, (video, signer) in enumerate(sources * copies):
                folder = self.root / sign / str(seq)
                folder.mkdir(parents=True)
                np.save(folder / "0.npy", np.array([hash((sign, video)) % 1000, seq]))
                if video:
                    source = {"source_video": video, "signer_id": signer}
                    (folder / "source.json").write_text(json.dumps(source), encoding="utf-8")
        with patch.object(self.module.Utilities, "setup_logging", return_value=MagicMock(spec=logging.Logger)):
            labeller = self.module.DataLabelling(100, list(videos), 1, self.root)
        self.output = StringIO()
        with redirect_stdout(self.output):
            return labeller, labeller.split_data()

    def assert_disjoint(self, splits, *keys):
        members = [{tuple(s[k] for k in keys) for s in splits[name]} for name in SPLITS]
        for name, group in zip(SPLITS, members, strict=True):
            self.assertTrue(group, f"{name} is empty")
        self.assertEqual(sum(map(len, members)), len(set.union(*members)), f"{keys} shared between splits")

    def test_no_video_is_in_two_splits(self):
        # same filenames in both folders: they are different videos
        videos = {sign: [(f"{i}.mp4", None) for i in range(5)] for sign in ("HOLA", "ADIOS")}
        labeller, _ = self.split(videos)
        self.assertEqual(labeller.splits["grouped_by"], "video")
        self.assert_disjoint(labeller.splits, "sign", "source_video")
        for name in SPLITS:
            self.assertEqual({s["sign"] for s in labeller.splits[name]}, {"HOLA", "ADIOS"})

    def test_no_signer_is_in_two_splits_with_three_signers(self):
        people = ("PA", "YO", "MAR")
        videos = {sign: [(f"{sign}{i}({p}).mp4", p) for i, p in enumerate(people * 2)] for sign in ("HOLA", "ADIOS")}
        labeller, _ = self.split(videos)
        self.assertEqual(labeller.splits["grouped_by"], "signer")
        self.assert_disjoint(labeller.splits, "signer_id")

    def test_groups_by_video_when_signers_are_few_or_unknown(self):
        for case, people in {"two signers": ("PA", "YO"), "one unknown": ("PA", "YO", "MAR", None)}.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                self.root = Path(folder)
                labeller, _ = self.split({"HOLA": [(f"{i}.mp4", p) for i, p in enumerate(people * 3)]})
                self.assertEqual(labeller.splits["grouped_by"], "video")
                self.assert_disjoint(labeller.splits, "source_video")

    def test_membership_describes_the_returned_arrays(self):
        labeller, arrays = self.split({s: [(f"{i}.mp4", None) for i in range(4)] for s in ("HOLA", "ADIOS")})
        for name, x, y in zip(SPLITS, arrays[:3], arrays[3:], strict=True):
            self.assertEqual(len(x), len(y))
            described = [(hash((m["sign"], m["source_video"])) % 1000, m["sequence"]) for m in labeller.splits[name]]
            self.assertEqual([tuple(row) for row in x[:, 0]], described)
            self.assertEqual([labeller.signs[i] for i in y.argmax(axis=1)], [m["sign"] for m in labeller.splits[name]])

    def test_sign_with_two_videos_only_trains_and_warns(self):
        labeller, _ = self.split(
            {"HOLA": [(f"{i}.mp4", None) for i in range(3)], "ADIOS": [("a.mp4", None), ("b.mp4", None)]}
        )
        self.assertEqual({s["sign"] for s in labeller.splits["test"]}, {"HOLA"})
        self.assertEqual({s["sign"] for s in labeller.splits["val"]}, {"HOLA"})
        self.assertIn("ADIOS no tiene secuencias en: val, test", self.output.getvalue())

    def test_data_that_cannot_be_split_is_refused(self):
        cases = {
            "one video": ([("a.mp4", None)], "3 videos"),
            "extracted before source.json": ([(None, None)] * 5, "opción 3"),
            "no sequences": ([], "opción 3"),
        }
        for case, (sources, message) in cases.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                self.root = Path(folder)
                with self.assertRaisesRegex(ValueError, message):
                    self.split({"HOLA": sources})


class TestMenuOption5(unittest.TestCase):
    def test_refused_split_returns_to_the_menu(self):
        app = load_app()
        app.DataLabelling.return_value.split_data.side_effect = ValueError("faltan videos")
        output = StringIO()
        with redirect_stdout(output):
            self.assertTrue(app.cmd_label_and_split_data(app.Context()))
        self.assertIn("faltan videos", output.getvalue())


class TestReport(TempDirTest):
    SIGNS = ("HOLA", "ADIOS", "SI", "NO", "MAL")

    def setUp(self):
        super().setUp()
        trainer = load_training().TrainingLSTM(list(self.SIGNS), 1, 30, Path(), self.root / "g.keras", 10)
        # MAL has no test data; true signs 0 0 1 2, predicted 0 1 1 3
        y_test = np.eye(5)[[0, 0, 1, 2]]
        trainer.labeller.split_data.return_value = (np.zeros((1, 30, 1662)), [0], np.zeros((4, 1)), [0], [0], y_test)
        trainer.labeller.splits = {"grouped_by": "video", "train": [], "val": [], "test": [{"sign": "HOLA"}]}
        self.output = StringIO()
        with redirect_stdout(self.output):
            trainer.option1(MagicMock())
        scores = [
            [9, 1, 2, 0, 0],
            [1, 9, 2, 0, 0],
            [1, 9, 2, 0, 0],
            [3, 2, 0, 9, 1],
        ]  # last one: SI is not in the top 3
        trainer.model.predict = lambda x: np.array(scores)
        self.trainer = trainer

    def read(self, name):
        return json.loads((self.root / name).read_text(encoding="utf-8"))

    def test_saving_the_model_saves_splits_and_metrics(self):
        with redirect_stdout(self.output):
            self.trainer.option3()
        self.assertEqual(self.read("g.splits.json"), self.trainer.labeller.splits)
        metrics = self.read("g.metrics.json")
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["top3_accuracy"], 0.75)
        self.assertEqual(metrics["signs"], list(self.SIGNS))
        self.assertEqual(
            metrics["confusion_matrix"],
            [[1, 1, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 1, 0], [0] * 5, [0] * 5],
        )
        self.assertEqual(metrics["per_sign"]["HOLA"]["recall"], 0.5)
        self.assertEqual(metrics["per_sign"]["ADIOS"]["recall"], 1.0)
        # HOLA 2/3, ADIOS 2/3, SI 0, NO 0 (predicted but wrong); MAL is neither tested nor predicted, so it is left out
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 2 / 3) / 4)
        self.assertNotIn("MAL", metrics["per_sign"])

    def test_option4_shows_the_report(self):
        with redirect_stdout(self.output):
            self.trainer.option4()
        shown = self.output.getvalue()
        for text in ("Macro-F1: 0.3333", "Top-3: 0.7500", "Matriz de confusión", "HOLA"):
            self.assertIn(text, shown)


if __name__ == "__main__":
    unittest.main()
