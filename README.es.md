# LEALE

**Entrena un modelo de IA que reconoce señas de LESCO (Lengua de Señas Costarricense) a partir de video.**

LEALE convierte tus propios videos de señas en puntos clave (keypoints) del cuerpo, las manos y la cara con MediaPipe. Luego entrena una red LSTM de Keras con esos puntos y reconoce las señas en vivo desde tu cámara web.

[![en](https://img.shields.io/badge/lang-en-red.svg)](README.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![Keras 3](https://img.shields.io/badge/keras-3-red.svg)](https://keras.io)
[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-green.svg)](LICENSE)

🌐 **Sitio web:** https://lealecr.com/ (presentación del proyecto, en español e inglés)

▶️ **Video tutorial:** https://youtu.be/BP-zg0obO7w

📖 **¿Quieres entender el código?** El [technical review](TECHNICAL_REVIEW.es.md) lo explica paso a paso, con palabras sencillas.

---

## Contenido

- [Cómo funciona](#cómo-funciona)
- [Inicio rápido](#inicio-rápido)
- [Flujo de trabajo](#flujo-de-trabajo)
- [Workspaces y configuración](#workspaces-y-configuración)
- [Otros backends de Keras](#otros-backends-de-keras)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Contribuir](#contribuir)
- [Créditos](#créditos)

---

## Cómo funciona

```mermaid
flowchart LR
    A[Videos de señas] -->|MediaPipe Holistic| B[Puntos clave<br/>arreglos .npy]
    B -->|etiquetar + dividir| C[Conjuntos de entrenamiento / validación / prueba]
    C -->|LSTM de Keras| D[Modelo .keras<br/>+ .labels.json]
    D --> E[Detección en vivo con la cámara]
```

1. Grabas cada seña varias veces.
2. MediaPipe extrae los puntos clave de cada cuadro (frame).
3. Cada video se convierte en una secuencia de cuadros. La LSTM aprende a distinguir las secuencias.
4. El modelo entrenado corre sobre la imagen de tu cámara en tiempo real.

---

## Inicio rápido

> [!IMPORTANT]
> Usa la rama `main`. Las demás ramas son trabajo en progreso y pueden tener errores.

**Requisitos:** [`uv`](https://docs.astral.sh/uv/getting-started/installation/) y una cámara web para la detección en vivo. `uv` instala la versión correcta de Python (3.12) por ti.

```bash
git clone https://github.com/Tonysk8cr/LEALE.git
cd LEALE
uv sync                 # crea .venv e instala todo, TensorFlow incluido
uv run ./src/App.py     # inicia la aplicación
```

La aplicación es un menú de consola. Al abrirla, muestra los enlaces al repositorio y al [sitio web](https://lealecr.com/).

Todo lo que la aplicación lee y escribe (videos, puntos clave, modelo, registros) está en la carpeta `workspace/`. Git la ignora. Para mantener varios experimentos separados, mira [Workspaces y configuración](#workspaces-y-configuración).

---

## Flujo de trabajo

Usa las opciones del menú en este orden:

| # | Opción del menú | Qué hace |
|---|---|---|
| **1** | Crear directorios necesarios | Crea `Test_Videos/`, `MP_Data/` y `Unedited_videos/` en el workspace, con una subcarpeta por seña. |
| 2 | Editar y recortar videos | *Aún no está implementada.* No hace nada. |
| **3** | Procesar y extraer datos de video | Extrae los puntos clave de tus videos a `MP_Data/`. Primero pide la confianza de MediaPipe. |
| 4 | Procesar videos en lote | Pasa MediaPipe por los videos para que revises la detección. **No guarda datos.** |
| **5** | Label Data | Etiqueta las secuencias y las divide en entrenamiento, validación y prueba (cerca de 70 / 15 / 15), [sin compartir videos ni personas](#cómo-se-dividen-los-datos). |
| **6** | Train LSTM | Entrena el modelo. Dentro de su menú, la opción 3 guarda el modelo con sus archivos de etiquetas, división y métricas, y la opción 4 muestra el reporte de evaluación. |
| **7** | Detección en tiempo real | Carga el modelo guardado y abre la cámara para mostrar la seña reconocida en vivo. |
| 8 | Salir | Cierra la aplicación. |

### Paso 1: Agrega tus videos

Después de la opción **1**, coloca tus videos en la carpeta de cada seña. Numéralos desde 1:

```text
workspace/Test_Videos/
├── HOLA/
│   ├── HOLA1.mp4
│   ├── HOLA2.mp4
│   └── …
└── GRACIAS/
    ├── GRACIAS1.mp4
    └── …
```

Graba **al menos 3 videos distintos por seña**; entre más, mejor. Si participan varias personas, pon las iniciales de cada una entre paréntesis en el nombre del archivo, solo con letras: `HOLA1(YO).mp4`, `HOLA2(PA).mp4`.

> [!TIP]
> Con la opción 4 puedes revisar un video antes de extraerlo. Si faltan puntos, vuelve a grabar el video o baja la confianza.

### Cómo se dividen los datos

La extracción repite tus videos hasta llegar a la cantidad de secuencias configurada, así que las secuencias de un mismo video son casi idénticas. Para que el resultado de prueba sea honesto, todas van al mismo conjunto:

- **Por persona**, cuando todos los videos indican quién hace la seña y hay 3 personas o más: nadie aparece en dos conjuntos.
- **Por video**, en los demás casos: ningún video aparece en dos conjuntos. Una seña con menos de 3 videos solo se usa para entrenar, y la aplicación te avisa.

Los tamaños cuentan personas o videos, no secuencias, así que con pocos datos se alejan de 70 / 15 / 15. Con 3 personas, a cada conjunto le toca una.

> [!IMPORTANT]
> Los puntos clave extraídos antes de esta función no indican de qué video provienen. Ejecuta la opción 3 de nuevo y luego entrena y guarda con la opción 6.

### El modelo y sus archivos

La opción 6 guarda cuatro archivos juntos:

- `action_recognition_model.keras`: el modelo entrenado.
- `action_recognition_model.labels.json`: las señas en el orden en que el modelo las devuelve, más los cuadros y el tamaño de puntos clave que espera.
- `action_recognition_model.splits.json`: las secuencias, los videos y las personas de cada conjunto.
- `action_recognition_model.metrics.json`: exactitud, exactitud top-3, macro-F1, resultados por seña y matriz de confusión en el conjunto de prueba.

La opción 7 necesita el modelo y sus etiquetas. Si falta alguno, o no coinciden entre sí, se detiene con un error antes de abrir la cámara. Para arreglarlo, entrena y guarda de nuevo. Como las señas salen de este archivo, cambiar la lista de señas en el código nunca cambia lo que predice un modelo ya entrenado.

### Ver el progreso del entrenamiento

```bash
uv run tensorboard --logdir workspace/Logs
```

---

## Workspaces y configuración

Un **workspace** es una carpeta con un experimento: sus videos, puntos clave, modelo y registros.

- Sin argumentos, la aplicación usa `workspace/` con los valores por defecto de abajo.
- Con `--workspace`, usa la carpeta que le indiques y lee la configuración de su `config.json`:

```bash
uv run ./src/App.py --workspace /ruta/a/mi_proyecto
```

Ejemplo de `config.json`:

```json
{
  "project": { "name": "Huge Sign Language Library" },
  "experiment": { "name": "greetings_v1", "selected_actions": ["HOLA", "ADIOS", "SI", "NO"] },
  "paths": {
    "raw_video_dir": "Test_Videos",
    "processed_data_dir": "MP_Data_Greetings_30",
    "output_model_filename": "greetings_v1.keras"
  },
  "parameters": { "sequences_per_action": 100, "frames_per_sequence": 30, "detection_confidence": 0.7 },
  "training": { "epochs": 2000 }
}
```

| Campo | Valor por defecto | Significado |
|---|---|---|
| `experiment.selected_actions` | `HOLA`, `ADIOS`, `GRACIAS`, … (12 señas) | Las señas que aprende el modelo. Las demás carpetas de `raw_video_dir` se ignoran, así un mismo conjunto de videos sirve para muchos experimentos. |
| `paths.raw_video_dir` | `Test_Videos` | Dónde están los videos, una carpeta por seña. |
| `paths.processed_data_dir` | `MP_Data` | Dónde se guardan los puntos clave. Usa un nombre distinto por experimento para conservar los datos de cada uno. |
| `paths.output_model_filename` | `action_recognition_model.keras` | El archivo del modelo. Su archivo de etiquetas se guarda al lado. |
| `parameters.sequences_per_action` | `100` | Secuencias por seña. |
| `parameters.frames_per_sequence` | `30` | Cuadros por secuencia. |
| `parameters.detection_confidence` | `0.7` | Confianza de detección de MediaPipe. La aplicación igual la pregunta antes de extraer y de detectar. |
| `training.epochs` | `2000` | Máximo de épocas de entrenamiento. Se detiene antes si la pérdida de validación deja de mejorar. |

- Las rutas son relativas al workspace y deben quedar dentro de él: se rechazan las rutas absolutas, las de red y las que usan `..`. También se rechazan los enlaces que llevan afuera.
- Cada seña se usa como nombre de carpeta, así que no puede contener `/` ni `\`.
- Cualquier campo que omitas usa su valor por defecto.
- Si un valor no es válido, la aplicación se detiene al iniciar y dice cuál campo está mal.
- `app.log` y la carpeta `Logs/` de TensorBoard también se escriben dentro del workspace.
- Los valores por defecto están en la clase `Context` de [`src/App.py`](src/App.py).

> [!CAUTION]
> Abre solo workspaces y modelos `.keras` de personas en quienes confíes. LEALE revisa `config.json` y Keras carga los modelos en modo seguro, pero un archivo hecho para causar daño aún puede ser peligroso.

> [!WARNING]
> Elige tus señas **antes** de usar la opción 1. Si cambias la lista después, repite las opciones 1, 3, 5 y 6.

---

## Otros backends de Keras

TensorFlow es el backend por defecto. Para usar JAX o PyTorch, ejecuta:

Windows (PowerShell):

```powershell
# JAX
$env:KERAS_BACKEND = "jax"; uv run --group jax ./src/App.py

# PyTorch
$env:KERAS_BACKEND = "torch"; uv run --group torch ./src/App.py
```

La variable queda activa hasta que cierres la terminal. Para volver a TensorFlow, ejecuta `Remove-Item Env:KERAS_BACKEND`.

macOS / Linux:

```bash
# JAX
uv run --group jax env KERAS_BACKEND=jax python ./src/App.py

# PyTorch
uv run --group torch env KERAS_BACKEND=torch python ./src/App.py
```

---

## Estructura del proyecto

```text
LEALE/
├── src/                             # código fuente
│   ├── App.py                       # punto de entrada: menú, --workspace y config.json
│   ├── CreateProjectDirsCommand.py  # opción 1: creación de carpetas
│   ├── MediapipeHolistic.py         # extracción de puntos con MediaPipe
│   ├── DataExtraction.py            # opción 3: videos → .npy
│   ├── VideoBatchProcessor.py       # opciones 3–4: recorre los videos
│   ├── DataLabelling.py             # opción 5: etiquetas y división de datos
│   ├── TrainingLSTM.py              # opción 6: modelo LSTM y entrenamiento
│   ├── RealtimePrediction.py        # opción 7: detección con la cámara
│   ├── VideoEditor.py               # opción 2 (en desarrollo)
│   ├── Strings.py                   # todos los textos de la consola
│   └── Utilities.py                 # registros (logging) y funciones compartidas
├── tests/                           # pruebas unitarias
├── TECHNICAL_REVIEW.es.md           # el código explicado (TECHNICAL_REVIEW.md en inglés)
└── workspace/                       # workspace por defecto (fuera de git)
    ├── Test_Videos/                 # tus videos, una carpeta por seña
    ├── Unedited_videos/             # grabaciones originales antes de recortar
    ├── MP_Data/                     # puntos clave extraídos
    ├── Logs/                        # registros de TensorBoard
    ├── action_recognition_model.keras
    ├── action_recognition_model.labels.json
    ├── action_recognition_model.splits.json
    ├── action_recognition_model.metrics.json
    └── app.log
```

---

## Contribuir

LEALE es código abierto bajo la [Licencia MIT](LICENSE). Úsalo libremente, y por favor no le cobres a otros por él. El proyecto existe para ayudar a quienes más lo necesitan.

¿Quieres participar o tienes una idea? ¡Nos encantará leerte! Inicia una conversación en [Discussions](https://github.com/Tonysk8cr/LEALE/discussions) o abre un pull request directamente. Si encaja con el propósito del proyecto y con su código, lo aceptaremos con mucho gusto.

Para contribuir con código (el [technical review](TECHNICAL_REVIEW.es.md) te ayuda a ubicarte):

1. Crea una rama por issue a partir de `main` y abre tu pull request hacia `main`.
2. Instala las herramientas de desarrollo y los hooks de lint:
   ```bash
   uv sync --group dev
   uv run pre-commit install
   ```
3. Ruff formatea y revisa tu código en cada commit.
4. Corre las pruebas antes de abrir el pull request:
   ```bash
   uv run python -m unittest discover -s tests
   ```

### Desarrollado por

- [@Tonysk8cr](https://github.com/Tonysk8cr)
- [@eariassoto](https://github.com/eariassoto)

## Créditos

LEALE está basado en [ActionDetectionforSignLanguage](https://github.com/nicknochnack/ActionDetectionforSignLanguage) de [@nicknochnack](https://github.com/nicknochnack). Partes de su código se adaptaron y ampliaron para LESCO.
