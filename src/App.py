# Developed by Anthony Villalobos 08/01/2025
# Adapted to use a VIDEO instead of the camera
# Updated by Anthony Villalobos 23/09/2025

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

from CreateProjectDirsCommand import CreateProjectDirsCommand
from DataLabelling import DataLabelling
from RealtimePrediction import RealtimeDetection
from Strings import Strings
from TrainingLSTM import TrainingLSTM
from Utilities import Utilities
from VideoBatchProcessor import VideoBatchProcessor

DEFAULT_WORKSPACE = Path(__file__).resolve().parents[1] / "workspace"  # used when --workspace is not given
logger = logging.getLogger(__name__)  # its file is set in main(), once the workspace is known


@dataclass
class Context:
    DEFAULT_REPETITIONS = 100
    DEFAULT_FRAMES = 30
    # Use Tuple for immutable default configuration
    DEFAULT_SIGNS: tuple[str, ...] = (
        "HOLA",
        "ADIOS",
        "GRACIAS",
        "POR FAVOR",
        "SI",
        "NO",
        "BUENO",
        "MAL",
        "COMER",
        "BEBER",
        "CASA",
        "TRABAJAR",
    )
    DEFAULT_CONFIDENCE = 0.7
    DEFAULT_EPOCHS = 2000
    DEFAULT_MODEL_FILENAME = "action_recognition_model.keras"

    repetitions: int = DEFAULT_REPETITIONS
    frames: int = DEFAULT_FRAMES
    # Convert tuple to list on initialization
    signs: list[str] = field(default_factory=lambda: list(Context.DEFAULT_SIGNS))
    video_paths: str = ""
    mp_path: str = ""
    unedited_videos: str = ""
    workspace_path: Path = field(default_factory=lambda: DEFAULT_WORKSPACE)
    confidence: float = DEFAULT_CONFIDENCE
    epochs: int = DEFAULT_EPOCHS
    model_path: str = ""

    def __str__(self) -> str:
        return (
            f"Configuración - Repeticiones: {self.repetitions}, "
            f"Frames por secuencia: {self.frames}, "
            f"Signos: {self.signs}, "
            f"Confianza: {self.confidence}, "
            f"Workspace: {self.workspace_path}"
        )


def _path_inside(workspace: Path, field_name: str, value: object) -> str:
    """Return value as a path in the workspace; raise ValueError if it is not text or leads outside."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} debe ser un texto con una ruta dentro del workspace")
    # PureWindowsPath understands both / and \. Checked before resolve(), which would contact a network path.
    pure = PureWindowsPath(value)
    if pure.anchor or ".." in pure.parts or not (workspace / value).resolve().is_relative_to(workspace):
        raise ValueError(f"{field_name} debe ser una ruta relativa dentro del workspace, sin '..': {value}")
    return str(workspace / value)


def load_workspace(workspace: Path) -> Context:
    """Build the Context from <workspace>/config.json. Missing fields keep the defaults; bad values raise ValueError."""
    workspace = workspace.resolve()
    config_path = workspace / "config.json"
    if not config_path.is_file():
        raise ValueError(f"No se encontró {config_path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{config_path} no es un JSON válido: {e}") from e
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} debe contener un objeto JSON")

    sections = {name: config.get(name, {}) for name in ("project", "experiment", "paths", "parameters", "training")}
    for name, section in sections.items():
        if not isinstance(section, dict):
            raise ValueError(f"{name} debe ser un objeto JSON")
    experiment, paths, parameters = sections["experiment"], sections["paths"], sections["parameters"]

    signs = experiment.get("selected_actions", list(Context.DEFAULT_SIGNS))
    if not signs or not isinstance(signs, list) or not all(isinstance(s, str) and s.strip() for s in signs):
        raise ValueError("experiment.selected_actions debe ser una lista de nombres de signos")
    signs = [s.strip().upper() for s in signs]  # video folders are matched upper-cased
    for sign in signs:
        if PureWindowsPath(sign).name != sign or not sign.strip(". "):  # each sign is used as a folder name
            raise ValueError(f"experiment.selected_actions: '{sign}' no es un nombre de carpeta válido")
    repetitions = parameters.get("sequences_per_action", Context.DEFAULT_REPETITIONS)
    frames = parameters.get("frames_per_sequence", Context.DEFAULT_FRAMES)
    epochs = sections["training"].get("epochs", Context.DEFAULT_EPOCHS)
    for name, value in (
        ("parameters.sequences_per_action", repetitions),
        ("parameters.frames_per_sequence", frames),
        ("training.epochs", epochs),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} debe ser un entero positivo")
    model_filename = paths.get("output_model_filename", Context.DEFAULT_MODEL_FILENAME)
    if not isinstance(model_filename, str) or not model_filename.endswith(".keras"):
        raise ValueError("paths.output_model_filename debe terminar en .keras")
    confidence = parameters.get("detection_confidence", Context.DEFAULT_CONFIDENCE)
    if isinstance(confidence, bool) or not isinstance(confidence, int | float) or not 0 <= confidence <= 1:
        raise ValueError("parameters.detection_confidence debe estar entre 0 y 1")

    logger.info(
        f"Workspace {workspace}: proyecto '{sections['project'].get('name', '')}', experimento '{experiment.get('name', '')}'"
    )
    return Context(
        repetitions=repetitions,
        frames=frames,
        signs=signs,
        video_paths=_path_inside(workspace, "paths.raw_video_dir", paths.get("raw_video_dir", "Test_Videos")),
        mp_path=_path_inside(workspace, "paths.processed_data_dir", paths.get("processed_data_dir", "MP_Data")),
        unedited_videos=str(workspace / "Unedited_videos"),
        workspace_path=workspace,
        confidence=float(confidence),
        epochs=epochs,
        model_path=_path_inside(workspace, "paths.output_model_filename", model_filename),
    )


# Options for the main menu
# ---------------------------------


def _get_user_confidence(current_confidence: float) -> float:
    """Helper to prompt user for confidence level and validate input."""
    print(Strings.Confidence.PROMPT.format(current_confidence))
    user_input = input(Strings.Confidence.INPUT)
    try:
        val = float(user_input)
        if 0 <= val <= 1:
            print(Strings.Confidence.SET_MSG.format(val))
            return val
        print(Strings.Confidence.OUT_OF_RANGE.format(current_confidence))
    except ValueError:
        print(Strings.Confidence.INVALID_INPUT)

    print(Strings.Confidence.SET_MSG.format(current_confidence))
    return current_confidence


def _create_video_processor(ctx: Context, confidence: float, directory: str | None = None) -> VideoBatchProcessor:
    """Helper to create a VideoBatchProcessor instance with current context."""
    return VideoBatchProcessor(
        directory=directory,
        repetitions=ctx.repetitions,
        signs=ctx.signs,
        frames=ctx.frames,
        confidence=confidence,
        mp_path=ctx.mp_path,
    )


def cmd_create_project_directories(ctx: Context) -> bool:
    """Create the required project directory structure."""
    command = CreateProjectDirsCommand(
        Path(ctx.mp_path), Path(ctx.video_paths), Path(ctx.unedited_videos), ctx.repetitions, signs=ctx.signs
    )
    return command.execute()


def cmd_video_editing_placeholder(ctx: Context) -> bool:
    return True  # Placeholder for future video editing command


# Sub menu for option 3
def cmd_extract_data_from_videos(ctx: Context) -> bool:
    """Extract keypoint data from video files."""
    confidence = _get_user_confidence(ctx.confidence)
    logger.info(f"Confianza establecida en: {confidence}")

    # Main menu for data extraction
    print(Strings.ExtractData.MENU)
    user_choice = input(Strings.ExtractData.INPUT_OPTION)
    logger.info(f"El usuario seleccionó {user_choice} en el menú de extracción de datos")

    if user_choice == "1":
        print(Strings.ExtractData.EXTRACTING_SPECIFIC)
        try:
            single_video_path = input(Strings.ExtractData.INPUT_VIDEO_PATH).strip('"')
            if not single_video_path or not Path(single_video_path).exists():
                print(Strings.ExtractData.NO_VIDEO_SPECIFIED + "\n")
                return True
            processor = _create_video_processor(ctx, confidence, directory=single_video_path)
            processor.extract_single_path()
        except Exception as e:
            logger.error(f"Error al procesar el video específico: {e}")
            print(f"Error al procesar el video específico: {e}")
    elif user_choice == "2":
        try:
            print(Strings.ExtractData.EXTRACTING_ALL)
            processor = _create_video_processor(ctx, confidence, directory=ctx.video_paths)
            processor.extract_parent_path()
        except Exception as e:
            logger.error(f"Error al procesar los videos en lote: {e}")
            print(f"Error al procesar los videos en lote: {e}")
    elif user_choice == "3":
        print(Strings.ProcessBatch.RETURNING_MAIN)
    else:
        print(Strings.MainMenu.INVALID_OPTION)

    return True


# sub menu for option 4
def cmd_process_video_batch(ctx: Context) -> bool:
    """Process a batch of videos."""
    confidence = _get_user_confidence(ctx.confidence)
    logger.info(f"Confianza establecida en: {confidence}")

    # Menu for batch video processing
    print(Strings.ProcessBatch.MENU)
    user_choice2 = input(Strings.ProcessBatch.INPUT_OPTION)
    logger.info(f"El usuario seleccionó {user_choice2} en el menú de procesamiento de videos")

    if user_choice2 == "1":
        try:
            processor = _create_video_processor(ctx, confidence, directory=ctx.video_paths)
            processor.train()
        except Exception as e:
            logger.error(f"Error al procesar los videos en lote: {e}")
            print(f"Error al procesar los videos en lote: {e}")
    elif user_choice2 == "2":
        print(Strings.ProcessBatch.RETURNING_MAIN)
    else:
        print(Strings.MainMenu.INVALID_OPTION)

    return True


def cmd_label_and_split_data(ctx: Context) -> bool:
    """Label the extracted data and split it into training and validation sets."""
    labeller = DataLabelling(repetitions=ctx.repetitions, signs=ctx.signs, frames=ctx.frames, mp_path=ctx.mp_path)
    try:
        labeller.split_data()
    except ValueError as e:
        logger.error(f"Error al dividir los datos: {e}")
        print(f"Error al dividir los datos: {e}")
    return True


def cmd_train_lstm_model(ctx: Context) -> bool:
    """Build and train the LSTM model using the processed data."""
    training = TrainingLSTM(
        signs=ctx.signs,
        repetitions=ctx.repetitions,
        frames=ctx.frames,
        mp_path=ctx.mp_path,
        model_path=ctx.model_path,
        epochs=ctx.epochs,
    )
    training.build_model()
    return True


def cmd_run_realtime_detection(ctx: Context) -> bool:
    """Perform real-time gesture detection using the camera."""
    confidence = _get_user_confidence(ctx.confidence)

    # Real-time detection
    print(Strings.RealtimeDetection.TEST_MSG)
    deteccion = RealtimeDetection(confidence=confidence, model_path=ctx.model_path)
    deteccion.real_time_detection()
    return True


def cmd_exit_program() -> bool:
    """Terminate the program execution."""
    logger.info("Saliendo del programa.")
    print(Strings.Exit.GOODBYE)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="LEALE")
    parser.add_argument("--workspace", type=Path, help="Carpeta con config.json; todo se lee y guarda ahí")
    args = parser.parse_args()

    if args.workspace:
        if args.workspace.is_dir():  # a missing folder is reported by load_workspace below
            Utilities.setup_logging(str(args.workspace / "app.log"))
        try:
            ctx = load_workspace(args.workspace)
        except ValueError as e:
            logger.error(f"Configuración inválida: {e}")
            raise SystemExit(f"Configuración inválida: {e}") from e
    else:
        DEFAULT_WORKSPACE.mkdir(exist_ok=True)
        Utilities.setup_logging(str(DEFAULT_WORKSPACE / "app.log"))
        ctx = Context(
            video_paths=str(DEFAULT_WORKSPACE / "Test_Videos"),
            mp_path=str(DEFAULT_WORKSPACE / "MP_Data"),
            unedited_videos=str(DEFAULT_WORKSPACE / "Unedited_videos"),
            model_path=str(DEFAULT_WORKSPACE / Context.DEFAULT_MODEL_FILENAME),
        )

    logger.info("Programa iniciado")

    logger.info(str(ctx))

    print(Strings.MainMenu.WELCOME_MESSAGE)

    menu = True
    while menu:
        print(Strings.MainMenu.HEADER)
        menu_items = [
            (Strings.MainMenu.OPTION_CREATE_DIRECTORIES, lambda: cmd_create_project_directories(ctx)),
            (Strings.MainMenu.OPTION_EDIT_VIDEO, lambda: True),  # Placeholder for future video editing command
            (
                Strings.MainMenu.OPTION_EXTRACT_DATA,
                lambda: cmd_extract_data_from_videos(ctx),
            ),
            (
                Strings.MainMenu.OPTION_PROCESS_BATCH,
                lambda: cmd_process_video_batch(ctx),
            ),
            (Strings.MainMenu.OPTION_LABEL_DATA, lambda: cmd_label_and_split_data(ctx)),
            (Strings.MainMenu.OPTION_TRAIN_MODEL, lambda: cmd_train_lstm_model(ctx)),
            (Strings.MainMenu.OPTION_REALTIME_DETECTION, lambda: cmd_run_realtime_detection(ctx)),
            (Strings.MainMenu.OPTION_EXIT, lambda: cmd_exit_program()),
        ]

        # Display menu items starting from index 1
        for i, (desc, _) in enumerate(menu_items, 1):
            print(f"{i}. {desc}")
        print()

        user_choice = input(Strings.MainMenu.INPUT_OPTION.format(1, len(menu_items)))
        logger.info(f"El usuario seleccionó {user_choice} en el menú principal")

        if not user_choice.isdigit():
            print(Strings.MainMenu.INVALID_OPTION)
            logger.warning(f"Opción no válida seleccionada: {user_choice}")
            continue

        # Convert 1-based user input to 0-based index for list access
        choice_idx = int(user_choice) - 1
        if not (0 <= choice_idx < len(menu_items)):
            print(Strings.MainMenu.INVALID_OPTION)
            logger.warning(f"Opción no válida seleccionada: {user_choice}")
            continue

        _, command = menu_items[choice_idx]
        if not command():
            menu = False


if __name__ == "__main__":
    main()
