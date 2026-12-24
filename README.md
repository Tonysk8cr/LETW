# LEALE

**Train an AI model that recognizes LESCO (Costa Rican Sign Language) signs from video.**

LEALE turns your own sign videos into body, hand and face keypoints with MediaPipe. It trains a Keras LSTM on those keypoints and recognizes signs live from your webcam.

[![es](https://img.shields.io/badge/lang-es-yellow.svg)](README.es.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![Keras 3](https://img.shields.io/badge/keras-3-red.svg)](https://keras.io)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

🌐 **Website:** https://lealecr.com/ (project overview, in Spanish and English)

▶️ **Video tutorial:** https://youtu.be/BP-zg0obO7w

📖 **Want to understand the code?** The [technical review](TECHNICAL_REVIEW.md) explains it step by step, in simple words.

---

## Contents

- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Workflow](#workflow)
- [Workspaces and configuration](#workspaces-and-configuration)
- [Other Keras backends](#other-keras-backends)
- [Project structure](#project-structure)
- [Contributing](#contributing)
- [Credits](#credits)

---

## How it works

```mermaid
flowchart LR
    A[Sign videos] -->|MediaPipe Holistic| B[Keypoints<br/>.npy arrays]
    B -->|label + split| C[Train / val / test sets]
    C -->|Keras LSTM| D[Model .keras<br/>+ .labels.json]
    D --> E[Live webcam detection]
```

1. You record each sign several times.
2. MediaPipe extracts keypoints from every frame.
3. Each video becomes a sequence of frames. The LSTM learns to tell the sequences apart.
4. The trained model runs on your webcam feed in real time.

---

## Quick start

> [!IMPORTANT]
> Use the `main` branch. The other branches are work in progress and may be broken.

**Requirements:** [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and a webcam for live detection. `uv` installs the correct Python version (3.12) for you.

```bash
git clone https://github.com/Tonysk8cr/LEALE.git
cd LEALE
uv sync                 # creates .venv and installs everything, TensorFlow included
uv run ./src/App.py     # starts the app
```

The app is a console menu. Its prompts are in Spanish. When it opens, it shows the links to the repository and the [website](https://lealecr.com/).

Everything the app reads and writes (videos, keypoints, model, logs) lives in the `workspace/` folder. Git ignores it. To keep several experiments apart, see [Workspaces and configuration](#workspaces-and-configuration).

---

## Workflow

Run the menu options in this order:

| # | Menu option | What it does |
|---|---|---|
| **1** | Crear directorios necesarios | Creates `Test_Videos/`, `MP_Data/` and `Unedited_videos/` in the workspace, with one subfolder per sign. |
| 2 | Editar y recortar videos | *Not implemented yet.* Does nothing. |
| **3** | Procesar y extraer datos de video | Extracts keypoints from your videos into `MP_Data/`. Asks for the MediaPipe confidence first. |
| 4 | Procesar videos en lote | Runs MediaPipe over the videos so you can check detection. **Saves no data.** |
| **5** | Label Data | Labels the keypoint sequences and splits them into train, validation and test sets (about 70 / 15 / 15), [without sharing a video or signer](#how-the-data-is-split). |
| **6** | Train LSTM | Trains the model. Inside its menu, option 3 saves the model with its labels, split and metrics files, and option 4 shows the evaluation report. |
| **7** | Detección en tiempo real | Loads the saved model and opens the webcam to show the recognized sign live. |
| 8 | Salir | Exits. |

### Step 1: Add your videos

After option **1**, put your videos in the sign's folder. Number them from 1 up:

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

Record **at least 3 different videos per sign**; more is better. If several people sign, put each person's initials in parentheses in the filename, letters only: `HOLA1(YO).mp4`, `HOLA2(PA).mp4`.

> [!TIP]
> Option 4 lets you check a video before you extract it. If landmarks are missing, re-record the video or lower the confidence.

### How the data is split

Extraction repeats your videos to reach the configured number of sequences, so sequences from one video are almost identical. To keep the test result honest, they all go to the same set:

- **By signer**, when every video names its signer and there are 3 or more: nobody appears in two sets.
- **By video**, otherwise: no video appears in two sets. A sign with fewer than 3 videos is only used for training, and the app warns you.

Sizes count signers or videos, not sequences, so small datasets move away from 70 / 15 / 15. With 3 signers, each set gets one.

> [!IMPORTANT]
> Keypoints extracted before this feature don't record their source video. Run option 3 again, then train and save with option 6.

### The model and its files

Option 6 saves four files side by side:

- `action_recognition_model.keras`: the trained model.
- `action_recognition_model.labels.json`: the signs in the order the model outputs them, plus the frames and keypoint size it expects.
- `action_recognition_model.splits.json`: the sequences, videos and signers in each set.
- `action_recognition_model.metrics.json`: accuracy, top-3 accuracy, macro-F1, results per sign and confusion matrix on the test set.

Option 7 needs the model and its labels. If one is missing, or they don't match each other, it stops with an error before opening the webcam. Train and save again to fix it. Because the signs come from this file, editing the sign list in the code never changes what an already-trained model predicts.

### Watch training progress

```bash
uv run tensorboard --logdir workspace/Logs
```

---

## Workspaces and configuration

A **workspace** is a folder that holds one experiment: its videos, keypoints, model and logs.

- Without arguments, the app uses `workspace/` with the default settings below.
- With `--workspace`, it uses the folder you give it and reads the settings from its `config.json`:

```bash
uv run ./src/App.py --workspace /path/to/my_project
```

Example `config.json`:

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

| Field | Default | Meaning |
|---|---|---|
| `experiment.selected_actions` | `HOLA`, `ADIOS`, `GRACIAS`, … (12 signs) | The signs the model learns. Other folders in `raw_video_dir` are skipped, so one video pool serves many experiments. |
| `paths.raw_video_dir` | `Test_Videos` | Where the videos are, one folder per sign. |
| `paths.processed_data_dir` | `MP_Data` | Where the extracted keypoints go. Use a different name per experiment to keep each one's data. |
| `paths.output_model_filename` | `action_recognition_model.keras` | The model file. Its labels file is saved next to it. |
| `parameters.sequences_per_action` | `100` | Sequences per sign. |
| `parameters.frames_per_sequence` | `30` | Frames per sequence. |
| `parameters.detection_confidence` | `0.7` | MediaPipe detection confidence. The app still asks before extraction and detection. |
| `training.epochs` | `2000` | Maximum training epochs. Training stops earlier when validation loss stops improving. |

- Paths are relative to the workspace and must stay inside it: absolute paths, network paths and `..` are rejected. Links that lead outside are rejected too.
- Each sign is used as a folder name, so it can't contain `/` or `\`.
- Any field you leave out uses its default.
- If a value is invalid, the app stops at startup and says which field is wrong.
- `app.log` and the TensorBoard `Logs/` folder are written inside the workspace too.
- The defaults live in the `Context` class in [`src/App.py`](src/App.py).

> [!CAUTION]
> Only open workspaces and `.keras` models from people you trust. LEALE checks `config.json` and Keras loads models in safe mode, but a file made to cause harm can still be dangerous.

> [!WARNING]
> Choose your signs **before** you run option 1. If you change the list later, run options 1, 3, 5 and 6 again.

---

## Other Keras backends

TensorFlow is the default backend. To use JAX or PyTorch instead, run:

Windows (PowerShell):

```powershell
# JAX
$env:KERAS_BACKEND = "jax"; uv run --group jax ./src/App.py

# PyTorch
$env:KERAS_BACKEND = "torch"; uv run --group torch ./src/App.py
```

The variable stays set until you close the terminal. To go back to TensorFlow, run `Remove-Item Env:KERAS_BACKEND`.

macOS / Linux:

```bash
# JAX
uv run --group jax env KERAS_BACKEND=jax python ./src/App.py

# PyTorch
uv run --group torch env KERAS_BACKEND=torch python ./src/App.py
```

---

## Project structure

```text
LEALE/
├── src/                             # source code
│   ├── App.py                       # entry point: menu, --workspace and config.json
│   ├── CreateProjectDirsCommand.py  # option 1: folder setup
│   ├── MediapipeHolistic.py         # MediaPipe keypoint extraction
│   ├── DataExtraction.py            # option 3: videos → .npy
│   ├── VideoBatchProcessor.py       # options 3–4: loops over videos
│   ├── DataLabelling.py             # option 5: labels and data split
│   ├── TrainingLSTM.py              # option 6: LSTM model and training
│   ├── RealtimePrediction.py        # option 7: webcam detection
│   ├── VideoEditor.py               # option 2 (work in progress)
│   ├── Strings.py                   # all console text
│   └── Utilities.py                 # logging and shared helpers
├── tests/                           # unit tests
├── TECHNICAL_REVIEW.md              # the code explained (TECHNICAL_REVIEW.es.md in Spanish)
└── workspace/                       # default workspace (not in git)
    ├── Test_Videos/                 # your videos, one folder per sign
    ├── Unedited_videos/             # raw recordings before trimming
    ├── MP_Data/                     # extracted keypoints
    ├── Logs/                        # TensorBoard logs
    ├── action_recognition_model.keras
    ├── action_recognition_model.labels.json
    ├── action_recognition_model.splits.json
    ├── action_recognition_model.metrics.json
    └── app.log
```

---

## Contributing

LEALE is open source under the [MIT License](LICENSE). Use it freely, and please don't charge others for it. The project exists to help the people who need it most.

Want to take part, or have an idea? We'd love to hear from you! Start a conversation in [Discussions](https://github.com/Tonysk8cr/LEALE/discussions), or open a pull request directly. If it fits the project's purpose and its code, we'll gladly accept it.

To contribute code (the [technical review](TECHNICAL_REVIEW.md) helps you find your way around):

1. Create one branch per issue from `main` and open your pull request against `main`.
2. Install the dev tools and the lint hooks:
   ```bash
   uv sync --group dev
   uv run pre-commit install
   ```
3. Ruff formats and lints your code on every commit.
4. Run the tests before you open the pull request:
   ```bash
   uv run python -m unittest discover -s tests
   ```

### Developed by

- [@Tonysk8cr](https://github.com/Tonysk8cr)
- [@eariassoto](https://github.com/eariassoto)

## Credits

LEALE is based on [ActionDetectionforSignLanguage](https://github.com/nicknochnack/ActionDetectionforSignLanguage) by [@nicknochnack](https://github.com/nicknochnack). Parts of its code were adapted and extended for LESCO.
