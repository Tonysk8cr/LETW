"""Issue 20: training menu must not stack layers, crash before training, or exit on an invalid key."""

import importlib.util
import sys
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

SOURCE = Path(__file__).resolve().parents[1] / "src"


class FakeSequential:
    """Stands in for keras Sequential: records layers, no TensorFlow."""

    fail_fit = False

    def __init__(self):
        self.layers = []

    def add(self, layer):
        self.layers.append(layer)

    def compile(self, **kwargs):
        pass

    def fit(self, *args, **kwargs):
        if FakeSequential.fail_fit:
            raise RuntimeError("fit failed")

    def evaluate(self, *args):
        return 0.1, 0.9

    def predict(self, x):
        return [[1.0, 0.0] for _ in x]

    def save(self, path):
        pass


def load():
    keras = types.ModuleType("keras")
    stubs = {
        "keras": keras,
        "keras.callbacks": types.SimpleNamespace(
            EarlyStopping=MagicMock(), ReduceLROnPlateau=MagicMock(), TensorBoard=MagicMock()
        ),
        "keras.layers": types.SimpleNamespace(
            LSTM=MagicMock(), BatchNormalization=MagicMock(), Dense=MagicMock(), Dropout=MagicMock()
        ),
        "keras.models": types.SimpleNamespace(Sequential=FakeSequential),
        "keras.optimizers": types.SimpleNamespace(Adam=MagicMock()),
        "sklearn": types.ModuleType("sklearn"),
        "sklearn.metrics": types.SimpleNamespace(accuracy_score=MagicMock(), multilabel_confusion_matrix=MagicMock()),
        "DataLabelling": types.SimpleNamespace(DataLabelling=MagicMock()),
        "Utilities": types.SimpleNamespace(Utilities=types.SimpleNamespace(setup_logging=MagicMock)),
    }
    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("training_lstm_issue20", SOURCE / "TrainingLSTM.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class TestTrainingMenu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load()

    def setUp(self):
        FakeSequential.fail_fit = False
        self.trainer = self.module.TrainingLSTM(["HOLA", "ADIOS"], 1, 30, Path(), "model.keras", 10)
        self.split = ([0], [0], ["test"], [0], [0], [[1, 0]])
        self.trainer.labeller.split_data.return_value = self.split

    def menu(self, *keys):
        out = StringIO()
        with patch("builtins.input", side_effect=keys), redirect_stdout(out):
            self.trainer.build_model()
        return out.getvalue()

    def test_training_twice_gives_same_architecture(self):
        self.menu("1", "1", "5")
        first_layers = len(self.trainer.model.layers)
        self.menu("1", "5")
        self.assertEqual(len(self.trainer.model.layers), first_layers, "layers stacked on retrain")

    def test_options_before_training_ask_to_train_first(self):
        out = self.menu("2", "3", "4", "5")
        self.assertEqual(out.count("Debe entrenar el modelo primero"), 3)
        self.assertIsNone(self.trainer.model)

    def test_invalid_key_reshows_menu_and_keeps_model(self):
        # "x" after training must not leave the menu: "2" still runs on the trained model
        out = self.menu("1", "x", "2", "5")
        self.assertIn("Opción no válida", out)
        self.assertIn("Probando las predicciones", out)
        self.assertIsNotNone(self.trainer.model)

    def test_failed_retrain_keeps_previous_model_and_data(self):
        self.menu("1", "5")
        good_model = self.trainer.model
        FakeSequential.fail_fit = True
        self.trainer.labeller.split_data.return_value = ([9], [9], ["new"], [9], [9], [[0, 1]])
        out = self.menu("1", "5")
        self.assertIn("Error during model training", out)
        self.assertIs(self.trainer.model, good_model)
        self.assertEqual(self.trainer.x_test, ["test"], "split from failed run replaced the old data")

    def test_failed_first_training_keeps_options_locked(self):
        FakeSequential.fail_fit = True
        out = self.menu("1", "2", "5")
        self.assertIsNone(self.trainer.model)
        self.assertIn("Debe entrenar el modelo primero", out)


if __name__ == "__main__":
    unittest.main()
