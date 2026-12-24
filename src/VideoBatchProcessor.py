# Developed by Anthony Villalobos 08/01/2025
# Adapted to use a VIDEO instead of the camera
# Updated by Anthony Villalobos 23/09/2025

import time
from pathlib import Path

from DataExtraction import DataExtractor
from Utilities import Utilities


class VideoBatchProcessor:
    """
    Controls the batch processing of videos.
    Parameters:
        directory: The directory containing video files.
        repetitions: Number of sequences to extract per sign.
        signs: The list of signs that the model can recognize.
        frames: Number of frames per sequence.
    """

    def __init__(self, directory, repetitions, signs, frames, confidence, mp_path):
        self.directory = directory  # Here we store the directory where the videos are located
        self.data_extractor = DataExtractor(
            repetitions=repetitions, signs=signs, frames_per_sequence=frames, mp_path=mp_path
        )  # Instance of DataExtractor to handle video processing
        self.signs = signs
        self.frames = frames
        self.counter = 0
        self.logger = Utilities.setup_logging()
        self.confidence = confidence
        self.mp_path = mp_path

    def _videos_by_action(self):
        """Videos of the selected signs only; warns about selected signs that have no videos."""
        videos = Utilities.get_video_by_action(self.directory, actions=self.signs)
        missing = [s for s in self.signs if s.upper() not in videos]
        if missing:
            print(f"Advertencia: no hay videos en {self.directory} para: {', '.join(missing)}")
            self.logger.warning(f"No hay videos en {self.directory} para: {missing}")
        return videos

    def extract_single_path(self):
        """This extracts the keypoints
        Used when the user selects option 3 and then 1 from the main menu
        """

        # Use the static method to get video paths
        video_paths = Utilities.get_video_paths(self.directory)
        start_time = time.perf_counter()

        # Early exit if no videos are found
        if video_paths is None or len(video_paths) == 0:
            print("No se encontraron videos en el directorio especificado.")
            self.logger.warning("No se encontraron videos en el directorio especificado.")
            return

        for video_path in video_paths:
            print(f"\n=== Procesando video: {video_path} ===")
            self.logger.info(f"\n=== Procesando video: {video_path} ===")
            # DataExtractor's process_video already handles its own MediapipeHolistic, so no need for get_last_successful_keypoints here
            self.data_extractor.process_video(video_path, confidence=self.confidence)

        duration = time.perf_counter() - start_time
        print(f"\nExtracción completada\nDuración total: {duration:.2f} segundos")
        self.logger.info(f"\nExtracción completada\nDuración total: {duration:.2f} segundos")

    def train(self):
        """Runs detection once per video so the user can check it; saves nothing.
        Used when the user selects option 4 and then 1 from the main menu
        """
        all_videos = self._videos_by_action()
        self.counter = 0
        start_time = time.perf_counter()

        for action_name, video_paths in all_videos.items():
            print(f"\n=== Procesando acción: {action_name} ===")
            self.logger.info(f"\n=== Procesando acción: {action_name} ===")
            for video_path in video_paths:
                print(f"Procesando: {video_path}")
                self.logger.info(f"Procesando: {video_path}")

                keypoints, success = Utilities.get_last_successful_keypoints(video_path, confidence=self.confidence)
                self.counter += 1

                if success:
                    print(f"Keypoints extraídos correctamente, cantidad: {len(keypoints)}")
                    self.logger.info(f"Keypoints extraídos correctamente, cantidad: {len(keypoints)}")
                else:
                    print("No se detectaron landmarks.")
                    self.logger.warning("No se detectaron landmarks.")

        duration = time.perf_counter() - start_time
        print(f"\nProcesados: {self.counter} videos\nDuración total: {duration:.2f}")
        self.logger.info(f"\nProcesados: {self.counter} videos\nDuración total: {duration:.2f}")

    def extract_parent_path(self):
        """Processes all videos in the parent directory, assuming they are organized by action.
        Used when the user selects option 3 and then 2 from the main menu
        """
        action_video_dict = self._videos_by_action()
        start_time = time.perf_counter()

        for action, video_paths in action_video_dict.items():
            print(f"\n=== Procesando acción: {action} ===")
            self.logger.info(f"\n=== Procesando acción: {action} ===")
            action_folder_path = Path(video_paths[0]).parent  # All in the same action folder

            self.data_extractor.process_video(action_folder_path, confidence=self.confidence)

        duration = time.perf_counter() - start_time
        print(f"\nExtracción completada\nDuración total: {duration:.2f} segundos")
        self.logger.info(f"\nExtracción completada\nDuración total: {duration:.2f} segundos")
