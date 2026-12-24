# Developed by Anthony Villalobos 13/07/2025
# Updated by Anthony Villalobos 03/09/2025


import json
from pathlib import Path

import cv2
import numpy as np
from keras.models import load_model
from MediapipeHolistic import MediapipeHolistic
from Utilities import Utilities


class RealtimeDetection:
    """
    This class is used to perform the real time prediction using the webcam and the model previously trained.
    The signs, frames and feature size come from <model>.labels.json saved next to the model, never from the code's sign list.
    """

    def __init__(self, confidence, model_path):
        self.model_path = Path(model_path)
        self.signs = None
        self.frames = None
        self.feature_dim = None
        self.confidence = confidence
        self.logger = Utilities.setup_logging()
        self.sequence = []
        self.sentence = []
        self.predictions = []
        self.treshold = 0.7
        self.colors = [
            (245, 117, 16),
            (117, 245, 16),
            (16, 117, 245),
            (245, 16, 117),
            (117, 16, 245),
            (16, 245, 117),
            (245, 117, 117),
            (245, 117, 16),
            (117, 245, 16),
            (16, 117, 245),
        ]

    def real_time_detection(self):
        if not self.model_path.is_file():
            return self._abort(
                f"No se encontró el modelo {self.model_path}. Entrene y guarde el modelo primero (opción 6)."
            )
        try:
            model = load_model(str(self.model_path))
        except Exception as e:  # keras raises different types for a corrupt or incompatible file
            return self._abort(f"No se pudo cargar el modelo {self.model_path}: {e}")
        print(model.summary())
        try:
            self.load_labels(model, self.model_path.with_suffix(".labels.json"))
        except (FileNotFoundError, ValueError) as e:
            return self._abort(str(e))

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("No se puede acceder a la camara")
            self.logger.error("No se puede acceder a la camara")
            return None

        with MediapipeHolistic(
            min_detection_confidence=self.confidence, min_tracking_confidence=self.confidence
        ) as holistic:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                image, keypoints, success = holistic.process_frame(frame, draw_results=True)

                # an invalid frame is not predicted, but it is still shown: the window must open before anyone is detected
                valid = success and keypoints.shape == (self.feature_dim,)  # leave the comma
                if valid:
                    self.sequence.append(keypoints)
                    self.sequence = self.sequence[-self.frames :]
                else:
                    print("Keypoints inválidos, saltando frame")

                if valid and len(self.sequence) == self.frames:
                    preds = model.predict(np.expand_dims(self.sequence, axis=0))[0]
                    predicted_class = np.argmax(preds)
                    confidence = preds[predicted_class]

                    # shown on screen only: the log must not keep a record of what a person signed
                    print(f"Predicted: {self.signs[predicted_class]} with confidence {confidence:.3f}")

                    self.predictions.append(predicted_class)

                    if len(self.predictions) >= 10:
                        # Mode (Most frequent value), of the last 10 predictions
                        most_common = np.argmax(np.bincount(self.predictions[-10:]))

                        if (
                            most_common == predicted_class
                            and confidence > self.treshold
                            and (len(self.sentence) == 0 or self.signs[predicted_class] != self.sentence[-1])
                        ):
                            print(f"Añadiendo signo: {self.signs[predicted_class]}")
                            self.sentence.append(self.signs[predicted_class])

                    if len(self.sentence) > 5:
                        self.sentence = self.sentence[-5:]

                    # Visualize probabilities
                    image = self.visualize(image, preds)

                cv2.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
                cv2.putText(
                    image,
                    " ".join(self.sentence),
                    (3, 30),
                    cv2.FONT_HERSHEY_COMPLEX,
                    1,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow("Prueba", image)

                if cv2.waitKey(10) & 0xFF == ord("q"):
                    break

            cap.release()
            cv2.destroyAllWindows()
            return self.sentence  # Return the recognized sentence

    def load_labels(self, model, labels_path):
        """Read the labels file and refuse to run if it does not describe this model."""
        if not labels_path.exists():
            raise FileNotFoundError(f"No se encontró {labels_path}. Vuelva a entrenar y guardar el modelo.")
        try:
            labels = json.loads(labels_path.read_text(encoding="utf-8"))
            signs, frames, feature_dim = labels["signs"], labels["frames"], labels["feature_dim"]
        except json.JSONDecodeError as e:
            raise ValueError(f"{labels_path} no es un JSON válido: {e}") from e
        except KeyError as e:
            raise ValueError(f"A {labels_path} le falta el campo {e}. Vuelva a guardar el modelo.") from e

        if model.output_shape[-1] != len(signs):
            raise ValueError(
                f"El modelo tiene {model.output_shape[-1]} salidas pero labels.json tiene {len(signs)} signos"
            )
        if tuple(model.input_shape[1:]) != (frames, feature_dim):
            raise ValueError(
                f"Entrada del modelo {model.input_shape[1:]} no coincide con labels.json {(frames, feature_dim)}"
            )

        self.signs, self.frames, self.feature_dim = signs, frames, feature_dim

    def _abort(self, message):
        """Early exit before opening the camera: show and log why detection can't start."""
        print(f"Error: {message}")
        self.logger.error(message)
        return

    def visualize(self, input_frame, results):
        output_frame = input_frame.copy()
        for num, prob in enumerate(results):
            if isinstance(prob, (np.ndarray | list)):
                prob = prob.item() if np.size(prob) == 1 else float(prob[0])
            color = self.colors[num % len(self.colors)]
            cv2.rectangle(output_frame, (0, 60 + num * 40), (int(prob * 100), 90 + num * 40), color, -1)
            cv2.putText(
                output_frame,
                self.signs[num],
                (0, 85 + num * 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return output_frame
