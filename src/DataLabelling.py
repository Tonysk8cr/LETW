# Developed by Anthony Villalobos 08/01/2025
# Updated by Anthony Villalobos 30/12/2025

import json
from pathlib import Path

import numpy as np
from keras.utils import to_categorical
from sklearn.model_selection import GroupShuffleSplit
from Utilities import Utilities


class DataLabelling:
    """Class in charge of labelling the data extracted from the videos.
    Parameters:
    repetitions: Number of repetitions for each sign.
    Attributes:
    signs: List of signs to be used for labelling.
    label_map: Dictionary mapping each sign to a unique integer.
    repetitions: Number of repetitions for each sign.
    """

    def __init__(self, repetitions, signs, frames, mp_path):
        self.signs = signs
        self.label_map = {label: num for num, label in enumerate(self.signs)}
        self.repetitions = repetitions
        self.frames = frames
        self.mp_data = Path(mp_path)
        self.x_coordinate = None
        self.y_coordinate = None
        self.sources = []  # one {sign, sequence, source_video, signer_id} per row of x_coordinate
        self.splits = None  # filled by split_data
        self.logger = Utilities.setup_logging()

    def label_data(self):
        """Y corresponds to the labels of the signs; X corresponds to the keypoint coordinates.
        It uses one-hot encoding to convert the labels into a format suitable for training.
        Most of the print statements are used for debugging purposes.
        Returns: X, Y"""
        sequences, labels, sources = [], [], []
        sequence_count = self.repetitions  # 100 as specified on the main class
        sequence_length = self.frames

        print(
            f"[LabelData] Iniciando etiquetado → acciones: {len(self.signs)}, "
            f"secuencias por acción: {sequence_count}, frames/seq: {sequence_length}"
        )
        self.logger.info(
            f"[LabelData] Start: {len(self.signs)} signs, {sequence_count} seq/sign, {sequence_length} frames/seq"
        )

        for sign in self.signs:
            print(f"\n[LabelData] Acción: {sign}")
            self.logger.info(f"[LabelData] Acción: {sign}")
            for seq in range(sequence_count):  # 30 sequences
                seq_dir = self.mp_data / sign / str(seq)
                if not seq_dir.exists():
                    print(f"[LabelData] Secuencia {seq} no encontrada para acción {sign}, omitiendo...")
                    self.logger.warning(f"[LabelData] Secuencia {seq} no encontrada para acción {sign}, omitiendo...")
                    continue
                frame_paths = [seq_dir / f"{n}.npy" for n in range(sequence_length)]
                if not all(p.exists() for p in frame_paths):
                    # a partial sequence would break the (N, frames, 1662) shape, so skip it whole
                    print(f"[LabelData] Secuencia {seq} incompleta para acción {sign}, omitiendo...")
                    self.logger.warning(f"[LabelData] Secuencia {seq} incompleta para acción {sign}, omitiendo...")
                    continue
                sequences.append([np.load(p) for p in frame_paths])
                labels.append(self.label_map[sign])
                source = {"sign": sign, "sequence": seq, "source_video": None, "signer_id": None}
                source_path = seq_dir / Utilities.SOURCE_FILE
                if source_path.exists():  # missing in data extracted before the file existed; split_data refuses it
                    source.update(json.loads(source_path.read_text(encoding="utf-8")))
                sources.append(source)
        self.sources = sources
        self.x_coordinate = np.array(sequences)  # (N, 30, 1662)
        # num_classes keeps one column per sign even if a sign ended up with no sequences
        self.y_coordinate = to_categorical(labels, num_classes=len(self.signs)).astype(int)
        return self.x_coordinate, self.y_coordinate

    def _split_groups(self, indices, key, test_size, val_size, random_state):
        """Split sequence indices into train, val and test without sharing a value of key between them."""
        groups = np.array([self.sources[i][key] for i in indices])
        if len(set(groups)) < 3:
            return indices, indices[:0], indices[:0]  # one group per split is impossible: train only
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        rest, test = next(splitter.split(indices, groups=groups))
        # validation size relative to what remains after removing the test set
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=random_state)
        train, val = next(splitter.split(rest, groups=groups[rest]))
        return indices[rest[train]], indices[rest[val]], indices[test]

    def split_data(self, test_size=0.15, val_size=0.15, random_state=42):
        """Method in charge of splitting the data into three sets: train, validation and test.
        The sizes are fractions of the signers (3 or more, all known) or, otherwise, of each sign's videos.
        No signer or video is in two sets, because the sequences of one video are near-duplicates.
        self.splits records which sequences went to each set, in the order of the returned arrays.
        """

        # Loads the data if it is not already loaded
        if self.x_coordinate is None:
            self.label_data()

        if not self.sources:
            raise ValueError("No hay secuencias para dividir. Extraiga los datos primero (opción 3).")
        if any(s["source_video"] is None for s in self.sources):
            raise ValueError(
                "Hay secuencias que no indican de qué video provienen. Extraiga los datos de nuevo (opción 3)."
            )

        indices = np.arange(len(self.sources))
        signers = {s["signer_id"] for s in self.sources}
        by_signer = None not in signers and len(signers) >= 3
        if by_signer:
            parts = [self._split_groups(indices, "signer_id", test_size, val_size, random_state)]
        else:
            # one sign at a time: each sign gets its share of every set, and two signs can both have a "1.mp4"
            sign_of = np.array([s["sign"] for s in self.sources])
            parts = [
                self._split_groups(indices[sign_of == sign], "source_video", test_size, val_size, random_state)
                for sign in np.unique(sign_of)
            ]
        train, val, test = (np.concatenate(part) for part in zip(*parts, strict=True))
        if len(test) == 0:
            raise ValueError("Se necesitan al menos 3 videos distintos de un mismo signo para dividir los datos.")

        self.splits = {"grouped_by": "signer" if by_signer else "video"}
        for name, members in (("train", train), ("val", val), ("test", test)):
            self.splits[name] = [self.sources[i] for i in members]

        print(f"División por {'persona' if by_signer else 'video'}: ninguno se repite entre train, val y test")
        for sign in sorted({s["sign"] for s in self.sources}):
            absent = [n for n in ("train", "val", "test") if all(s["sign"] != sign for s in self.splits[n])]
            if absent:
                msg = f"Advertencia: {sign} no tiene secuencias en: {', '.join(absent)}. Agregue más videos o personas."
                print(msg)
                self.logger.warning(msg)

        x, y = self.x_coordinate, self.y_coordinate
        sizes = f"Train: {x[train].shape}, Val: {x[val].shape}, Test: {x[test].shape}"
        print(sizes)
        self.logger.info(sizes)
        return x[train], x[val], x[test], y[train], y[val], y[test]
