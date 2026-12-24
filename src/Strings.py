class Strings:
    class MainMenu:
        WELCOME_MESSAGE = (
            "Bienvenido a LEALE, el sistema encargado de crear modelos de reconocimiento de lenguaje de señas"
            "\nPara más información visite: https://github.com/Tonysk8cr/LEALE"
            "\nVisite nuestro sitio web: https://lealecr.com/"
            "\nDesarrollado por @Tonysk8cr \n"
        )
        HEADER = "Hola, seleccione una opción:"
        OPTION_CREATE_DIRECTORIES = "Crear directorios necesarios"
        OPTION_EDIT_VIDEO = "Editar y recortar videos"
        OPTION_EXTRACT_DATA = "Procesar y extraer datos de video"
        OPTION_PROCESS_BATCH = "Procesar videos en lote"
        OPTION_LABEL_DATA = "Label Data"
        OPTION_TRAIN_MODEL = "Train LSTM"
        OPTION_REALTIME_DETECTION = "Detección en tiempo real"
        OPTION_EXIT = "Salir"
        INPUT_OPTION = "Ingrese su opción ({}-{}): "
        INVALID_OPTION = "\nOpción no válida. Por favor, intente de nuevo. \n"

    class CreateDirs:
        CREATING = "Creando directorios necesarios...\n"
        CREATED = "Directorios creados en {} para las acciones: {}"
        CREATING_MP_DATA = "Creando folders para los numpy arrays en {}"
        CREATING_VIDEO_DIRS = "Creando directorio para los videos en {}"
        CREATING_UNEDITED_VIDEO_DIR = "Creando directorio para los videos sin editar en {}"

    class Confidence:
        PROMPT = "\nAntes de extraer los datos, especifique la confianza del modelo de mediapipe (entre 0 y 1), el valor por defecto es {}"
        PROMPT_DETECTION = "\nAntes de hacer la detección, especifique la confianza del modelo de mediapipe (entre 0 y 1), el valor por defecto es {}\n"
        INPUT = "Ingrese el valor de confianza: "
        OUT_OF_RANGE = "Valor fuera de rango, se usará el valor por defecto {}\n"
        INVALID_INPUT = "No se ingresó ningún valor, o el valor es inválido, se usará el valor por defecto\n"
        SET_MSG = "Confianza establecida en: {}\n"

    class ExtractData:
        MENU = (
            "\nExtracción de datos de video: "
            "Opciones: "
            "\n1. Extraer datos de un video específico "
            "\n2. Procesar todos los videos en un directorio"
            "\n3. Regresar \n"
        )
        INPUT_OPTION = "Seleccione una opción: "
        EXTRACTING_SPECIFIC = "Extrayendo datos de un video específico..."
        NO_VIDEO_SPECIFIED = (
            "Ruta no valida o inexistente, no se procesará ningún video. Regresando al menú principal...\n"
        )
        EXTRACTING_ALL = "Extrayendo datos de todos los videos de un directorio padre"
        INPUT_VIDEO_PATH = "Ingrese la ruta del video específico: "

    class ProcessBatch:
        MENU = (
            "\nOpciones de Procesamiento de videos: "
            "\nOjo solo para revisar los videos, no para extraer datos"
            "\n1. Procesar todos los videos en un directorio"
            "\n2. Regresar"
        )
        INPUT_OPTION = "Seleccione una opción: "
        RETURNING_MAIN = "Regresando al menú principal... \n"

    class RealtimeDetection:
        TEST_MSG = "Prueba de deteccion: "

    class Exit:
        GOODBYE = "\nSaliendo del programa. ¡Hasta luego!"
