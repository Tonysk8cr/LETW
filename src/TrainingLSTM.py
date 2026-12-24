# Developed by Anthony Villalobos 08/01/2025
# Updated by Anthony Villalobos 30/12/2025

import json
from pathlib import Path

import numpy as np
from DataLabelling import DataLabelling
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, TensorBoard
from keras.layers import LSTM, BatchNormalization, Dense, Dropout
from keras.models import Sequential
from keras.optimizers import Adam
from sklearn.metrics import accuracy_score, multilabel_confusion_matrix
from Utilities import Utilities


class TrainingLSTM:
    def __init__(self, signs, repetitions, frames, mp_path, model_path, epochs):
        self.model = None
        self.labeller = DataLabelling(signs=signs, repetitions=repetitions, frames=frames, mp_path=mp_path)
        self.signs = signs
        self.frames = frames
        self.model_path = Path(model_path)
        self.epochs = epochs
        self.input_shape = None  # (frames, feature_dim) of the trained model, written to the labels file on save
        self.logger = Utilities.setup_logging()

        # Data attributes
        self.x_train = None
        self.y_train = None
        self.x_val = None
        self.y_val = None
        self.x_test = None
        self.y_test = None

    # main menu options
    # requires self and tb as parameters
    def option1(self, tb):
        es = EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)

        rlrop = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)

        try:
            model = Sequential()
            # Split data (kept local until training succeeds, so a failed run leaves the previous model and its data intact)
            x_train, x_val, x_test, y_train, y_val, y_test = self.labeller.split_data()

            # Model
            # LSTM Layer 1

            """64 units, return_sequences=True to return the full sequence for the next LSTM layer,
            tanh activation function, recurrent_dropout to avoid overfitting
            BatchNormalization: Normalization to stabilize the learning process
            DropOut: turns some neurons off to avoid overfitting, 30% of the neurons will be turned off
            """
            # frames from config, feature_dim from the extracted keypoints
            input_shape = (self.frames, np.shape(x_train)[-1])
            model.add(
                LSTM(64, return_sequences=True, activation="tanh", input_shape=input_shape, recurrent_dropout=0.2)
            )
            model.add(BatchNormalization())
            model.add(Dropout(0.3))

            # LSTM Layer 2
            """Takes the data from the previous layer and returns the full sequence again.
            this helps to refine the features extracted by the first layer."""
            model.add(LSTM(64, return_sequences=True, activation="tanh", recurrent_dropout=0.2))
            model.add(BatchNormalization())
            model.add(Dropout(0.3))

            # LSTM Layer 3
            """Takes the data from the previous layer and returns the last output.
            This is the last LSTM layer before the dense layers."""
            model.add(LSTM(32, return_sequences=False, activation="tanh", recurrent_dropout=0.2))
            model.add(BatchNormalization())
            model.add(Dropout(0.3))

            # Fianl Dense Layers
            """After the final LSTM Layer we kerasreturn a vector of 32 units
            With this we want to move to the dense layers to classify the data.
            Relu is used here instead of tanh because it is more efficient for classification tasks.
            The final layer has the number of 16 to forze the model to learn the features of the data."""
            model.add(Dense(32, activation="relu"))
            model.add(Dropout(0.3))
            model.add(Dense(16, activation="relu"))
            model.add(Dropout(0.3))
            model.add(Dense(len(self.signs), activation="softmax"))

            # Compile the model
            """We use Adam optimizer with a learning rate of 9e-4, categorical_crossentropy loss and categorical_accuracy metric."""
            model.compile(
                optimizer=Adam(learning_rate=9e-4),
                loss="categorical_crossentropy",
                metrics=["categorical_accuracy"],
            )

            # Train the model
            model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=self.epochs, callbacks=[tb, es, rlrop])

            # Last evaluation in test
            loss, acc = model.evaluate(x_test, y_test)
        except Exception as e:
            print(f"Error during model training: {e}")
            self.logger.error(f"Error during model training: {e}")
            return None

        self.model = model
        self.input_shape = input_shape
        self.x_train, self.x_val, self.x_test, self.y_train, self.y_val, self.y_test = (
            x_train,
            x_val,
            x_test,
            y_train,
            y_val,
            y_test,
        )
        print(f"\nEvaluación final en test set:\n  Pérdida: {loss:.4f} | Precisión: {acc:.4f}")
        self.logger.info(f"\nEvaluación final en test set:\n  Pérdida: {loss:.4f} | Precisión: {acc:.4f}")
        return (self.x_test, self.y_test, self.x_val, self.y_val, self.x_train, self.y_train)

    # requires self, x_test and y_test as parameters
    def option2(self):
        print("\nProbando las predicciones en el conjunto de test:")
        self.logger.info("Probando las predicciones en el conjunto de test:")
        print("Predicciones para el primer video de test: ")
        self.logger.info("Predicciones para el primer video de test: ")
        res = self.model.predict(self.x_test)

        for i in range(len(self.x_test)):
            print("Resultado: ", self.signs[np.argmax(res[i])])
            self.logger.info(f"Resultado: {self.signs[np.argmax(res[i])]}")
            print("Valor en y: ", self.signs[np.argmax(self.y_test[i])])
            self.logger.info(f"Valor en y: {self.signs[np.argmax(self.y_test[i])]}")
            print("\n")

        return "Prueba de predicciones completada"

    def option3(self):
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(self.model_path))
        # index i of the model output is labels["signs"][i]; RealtimeDetection reads this instead of the code's sign list
        labels = {"signs": list(self.signs), "frames": self.input_shape[0], "feature_dim": int(self.input_shape[1])}
        labels_path = self.model_path.with_suffix(".labels.json")  # one per model, so several models can share a folder
        labels_path.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Modelo guardado como '{self.model_path}' con '{labels_path.name}'")
        self.logger.info(f"Modelo guardado como '{self.model_path}' con '{labels_path.name}'")

        return f"Modelo guardado como '{self.model_path}' con '{labels_path.name}'"

    def option4(self):
        print("Prueba de evaluación usando CM y Accuracy. \n")
        self.logger.info("Prueba de evaluación usando CM y Accuracy.")

        yhat = self.model.predict(self.x_test)
        ytrue = np.argmax(self.y_test, axis=1).tolist()
        yhat = np.argmax(yhat, axis=1).tolist()
        clasiffication = multilabel_confusion_matrix(ytrue, yhat)
        print(clasiffication)
        model_precission = accuracy_score(ytrue, yhat)
        print(model_precission)

        return "Evaluación completada"

    def option5(self):
        print("Saliendo del entrenamiento del modelo LSTM. ¡Hasta luego!")
        return False

    def build_model(self):
        # Callbacks
        log_dir = self.model_path.parent / "Logs"  # next to the model, so each workspace keeps its own TensorBoard runs
        tb = TensorBoard(log_dir=str(log_dir))

        """
        es = early stopping
        rlrop = ReduceLROnPlateau
        Early stopping used to check on validation loss if it is not improving after 20 epochs,
        it will stop training and restore the best weights
        If val_loss is not improving after 5 epochs it will reduce the learning rate by a factor of 0.5
        This is important to avoid overfitting and to help the model converge
        """

        exit_training = True
        while exit_training:
            print(
                "Hola, estamos en el entrenamiento del modelo LSTM \n"
                "Opciones: \n"
                "1. Entrenar el modelo LSTM \n"
                "2. Hacer un prueba de comparacion \n"
                "3. Guardar el modelo \n"
                "4. Evaluar el modelo \n"
                "5. Salir \n"
            )

            user_choice = input("Seleccione una opción: ")
            self.logger.info(f"User selected option {user_choice} in TrainingLSTM")

            options = {
                "1": lambda: self.option1(tb),
                "2": self.option2,
                "3": self.option3,
                "4": self.option4,
                "5": self.option5,
            }

            menu_option = options.get(user_choice)
            if menu_option is None:
                print("Opción no válida. Por favor, intente de nuevo. \n")
                continue
            # self.model stays None until option1 runs
            if user_choice in ("2", "3", "4") and self.model is None:
                print("Debe entrenar el modelo primero antes de realizar esta opción. \n")
                continue
            if menu_option() is False:
                exit_training = False
