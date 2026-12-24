# LEALE technical review

[![es](https://img.shields.io/badge/lang-es-yellow.svg)](TECHNICAL_REVIEW.es.md)

This document explains LEALE's code **step by step and decision by decision**, in simple words. You don't need to know anything about artificial intelligence to read it.

- To install and use LEALE, read the [README](README.md).
- To learn about the project, visit https://lealecr.com/.

**How to read it:** open the `src/` file being explained and keep it next to this page. The snippets are real code. Where you see `...`, a part was left out. Lines that repeat (imports, `print` and log messages) are explained only once, in [Pieces that repeat](#3-pieces-that-repeat).

## Contents

1. [The whole story](#1-the-whole-story)
2. [New words](#2-new-words)
3. [Pieces that repeat](#3-pieces-that-repeat)
4. [`App.py`: the front desk](#4-apppy-the-front-desk)
5. [`Strings.py`: the phrase notebook](#5-stringspy-the-phrase-notebook)
6. [`CreateProjectDirsCommand.py`: the empty boxes](#6-createprojectdirscommandpy-the-empty-boxes)
7. [`Utilities.py`: the toolbox](#7-utilitiespy-the-toolbox)
8. [`MediapipeHolistic.py`: connect the dots](#8-mediapipeholisticpy-connect-the-dots)
9. [`VideoBatchProcessor.py`: the one who hands out the work](#9-videobatchprocessorpy-the-one-who-hands-out-the-work)
10. [`DataExtraction.py`: from video to numbers](#10-dataextractionpy-from-video-to-numbers)
11. [`DataLabelling.py`: labels and three piles](#11-datalabellingpy-labels-and-three-piles)
12. [`TrainingLSTM.py`: the school](#12-traininglstmpy-the-school)
13. [`RealtimePrediction.py`: the live exam](#13-realtimepredictionpy-the-live-exam)
14. [`VideoEditor.py`: the empty room](#14-videoeditorpy-the-empty-room)
15. [The tests](#15-the-tests)
16. [Known limits](#16-known-limits)

---

## 1. The whole story

Imagine a robot that wants to learn some LESCO (Costa Rican Sign Language) signs. The robot doesn't understand videos: **it only understands numbers**. This is how LEALE helps:

1. **We prepare boxes**, one for each sign.
2. **We record videos** and put them in their box.
3. **We draw dots** on the body, face and hands, like a connect-the-dots drawing. We write down where each dot is. Now they are numbers!
4. **We add labels**: "these numbers are HOLA", "these are GRACIAS".
5. **The robot studies** many examples until it finds what makes them different.
6. **We give it an exam** with videos it has never seen.
7. **We put it in front of the camera**, and it says which sign it thinks it sees.

```mermaid
flowchart TD
    A[Videos per sign] --> B[VideoBatchProcessor<br/>hands out the videos]
    B --> C[DataExtraction<br/>picks 30 frames]
    C --> D[MediapipeHolistic<br/>1662 numbers per frame]
    D --> E[(MP_Data<br/>.npy files)]
    E --> F[DataLabelling<br/>labels and splits]
    F --> G[TrainingLSTM<br/>trains and saves]
    G --> H[(.keras model<br/>+ .labels.json)]
    H --> I[RealtimePrediction]
    J[Camera] --> K[MediapipeHolistic] --> I
    I --> L[Sign on screen]
```

`MediapipeHolistic` appears twice on purpose. The videos and the camera go through the same code, so in the exam the robot sees the same kind of numbers it studied.

---

## 2. New words

| Word | Simple explanation |
|---|---|
| **Frame** | One photo. A video is a pile of photos shown very fast. |
| **Keypoint** | A dot on the body, such as a fingertip, with its position in numbers. |
| **Sequence** | A group of frames in order. The default is 30. It is "one repetition" of the sign. |
| **Model** | The robot's brain, saved in a file. |
| **Neural network** | Lots of tiny knobs. Learning means turning them until the answers are right. |
| **LSTM** | A neural network with memory. It looks at the frames in order and remembers the earlier ones. |
| **Epoch** | One complete read of the book of examples. |
| **Overfitting** | Memorizing the answers instead of understanding the subject. |
| **Confidence** | How sure the robot is, from 0 (not at all) to 1 (completely). |
| **Workspace** | The backpack of one experiment: its videos, numbers, model and log. |
| **`.npy`** | A file that stores a NumPy list of numbers. |
| **JSON** | A text file of "name: value" pairs, easy to read for people and programs. |

---

## 3. Pieces that repeat

These lines appear in almost every file:

- **`import ...`**: borrows tools. `cv2` (OpenCV) opens videos, the camera and windows. `numpy` (`np`) works with big lists of numbers. `keras` builds the brain. `mediapipe` finds the dots on the body. `Path` handles file paths on Windows, macOS and Linux.
- **`print(...)`**: talks to the person using the program.
- **`self.logger.info(...)`, `.warning(...)` and `.error(...)`**: write in the diary, `app.log`. It tells you what happened after the screen is closed. That is why many messages appear twice in the code: once for the screen and once for the diary.
- **`class`**: the blueprint of an object. **`__init__`** is what happens when it is built: it stores in `self` what it will need later.
- **`try` / `except`**: "try this and, if something goes wrong, do this other thing instead of crashing".
- **`with ... as x`**: "use this and always close it at the end, even if there is an error".

**Decision: import from `keras`, never from `tensorflow`.** Keras is like a universal remote control: the same code works with TensorFlow, PyTorch or JAX. An automatic test guards this rule.

---

## 4. `App.py`: the front desk

This is the way in. It asks what you want to do and calls whoever knows how to do it. It does almost no heavy work.

### Where everything is kept

```python
DEFAULT_WORKSPACE = Path(__file__).resolve().parents[1] / "workspace"  # used when --workspace is not given
```

- `__file__` is the location of `App.py`.
- `.resolve()` turns it into a full address.
- `.parents[1]` climbs two steps: from `src/App.py` to the project folder.
- `/ "workspace"` adds the folder name.

**Why this way?** So LEALE finds its things no matter which folder you start it from. If the path were just `"workspace"`, it would change depending on where you are standing.

### `Context`: the backpack

```python
@dataclass
class Context:
    DEFAULT_REPETITIONS = 100
    DEFAULT_FRAMES = 30
```

`Context` carries all the settings: signs, number of frames, paths and confidence. `@dataclass` makes Python write the `__init__` for us.

| Default | What it means |
|---|---|
| `DEFAULT_REPETITIONS = 100` | 100 sequences are prepared per sign. |
| `DEFAULT_FRAMES = 30` | Each sequence has 30 frames. |
| `DEFAULT_SIGNS` | The 12 starting signs. |
| `DEFAULT_CONFIDENCE = 0.7` | MediaPipe must be at least 70% sure. |
| `DEFAULT_EPOCHS = 2000` | The most times the book can be read. It almost always stops earlier. |
| `DEFAULT_MODEL_FILENAME` | The name of the model file. |

```python
signs: list[str] = field(default_factory=lambda: list(Context.DEFAULT_SIGNS))
```

- `DEFAULT_SIGNS` is a **tuple**, a list written in ink: nobody can change it by accident.
- `default_factory` makes a **new** list for each `Context`. Without it, two backpacks could share one list, and changing one would change the other.

`__str__` describes the backpack in one sentence, which is then written in the diary.

**Why a single backpack?** Every command receives `ctx` and takes what it needs. That way nobody makes up their own paths.

### `_path_inside`: the guard at the door

```python
if not isinstance(value, str):
    raise ValueError(f"{field_name} debe ser un texto con una ruta dentro del workspace")
...
pure = PureWindowsPath(value)
if pure.anchor or ".." in pure.parts or not (workspace / value).resolve().is_relative_to(workspace):
```

A `config.json` may come from someone else. This guard stops it from reading or writing outside the workspace:

1. **Is it text?** If not, it is rejected.
2. **`pure.anchor`**: does it start at a root, such as `C:\`, `/` or a network address? Rejected.
3. **`".." in pure.parts`**: `..` means "go up one folder". Rejected.
4. **`.resolve().is_relative_to(workspace)`**: follows links and checks that the real destination is still inside.

**Why `PureWindowsPath` even on Linux?** Because it understands both `/` and `\`. The same file is checked the same way on every system.

**Why in that order?** `resolve()` could try to contact a network address, so the checks that only look at the text go first. Python stops evaluating an `or` as soon as it finds a true answer.

### `load_workspace`: read the instructions

It reads `config.json` and fills the backpack:

1. **Finds the file.** If it doesn't exist, it says so.
2. **Reads it as JSON.** If it is badly written, it explains the error.
3. **Checks that it is an object** (`{...}`), and that every section is one too.
4. **Checks the signs.** There must be at least one, and all must be text.
5. **Cleans the signs.** `s.strip().upper()` removes spaces at the ends and makes them upper case, because folders are compared in upper case.
6. **Checks that each sign works as a folder name.** `HOLA/ADIOS` or `..` don't.
7. **Checks the numbers.**
8. **Builds the `Context`** and sends every path through `_path_inside`.

```python
if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
    raise ValueError(f"{name} debe ser un entero positivo")
```

**Why check for `bool`?** A Python oddity: `True` counts as the number 1. Without this check, `"epochs": true` would be accepted as one epoch.

**Decision: use defaults when a field is missing, but stop when a field is wrong.** What is missing can be filled in safely. What is wrong is probably a typo, and it is better to say so at the start than after hours of training.

### `_get_user_confidence`: "how sure?"

It asks for a number between 0 and 1. If you type letters, nothing, or a number out of range, it uses the default and tells you. `float(user_input)` turns the text into a number and, if it can't, raises the `ValueError` that is caught below.

### The `cmd_*` commands

Each menu option has its function. They all return `True` ("keep showing the menu"), except `cmd_exit_program`, which returns `False` ("we are done").

| Option | Function | Calls |
|---|---|---|
| 1 | `cmd_create_project_directories` | `CreateProjectDirsCommand` |
| 2 | *(a function that does nothing)* | nobody yet |
| 3 | `cmd_extract_data_from_videos` | `VideoBatchProcessor` |
| 4 | `cmd_process_video_batch` | `VideoBatchProcessor` |
| 5 | `cmd_label_and_split_data` | `DataLabelling` |
| 6 | `cmd_train_lstm_model` | `TrainingLSTM` |
| 7 | `cmd_run_realtime_detection` | `RealtimeDetection` |
| 8 | `cmd_exit_program` | nobody |

Details that matter:

- `_create_video_processor` avoids repeating the same six arguments in options 3 and 4.
- For "one specific video", `.strip('"')` removes the quotes Windows adds when you copy a path.
- Options 3 and 4 catch errors so a damaged video doesn't close the whole program.
- Option 5 **checks** the data and shows the split, but doesn't save the result. Option 6 splits again on its own.

### `main`: the start-up order

1. `argparse` reads whether you typed `--workspace`.
2. **With `--workspace`:** it opens the diary in that folder and loads `config.json`. If something is wrong, `SystemExit` ends with a clear message.
3. **Without `--workspace`:** it creates `workspace/` if needed and uses the defaults.
4. It shows the welcome message, with the repository and https://lealecr.com/.
5. It repeats the menu until you choose to exit.

```python
for i, (desc, _) in enumerate(menu_items, 1):
    print(f"{i}. {desc}")
```

`enumerate(menu_items, 1)` counts from 1, because people count from 1. Python lists count from 0, which is why one is subtracted later:

```python
choice_idx = int(user_choice) - 1
if not (0 <= choice_idx < len(menu_items)):
```

**Why is the menu a list of (text, function) pairs?** To add an option you just add a pair. The numbers and the allowed range adjust by themselves.

**Why `lambda:`?** It is a note that says "do this **when I ask you to**". Without `lambda`, Python would run every option while building the list.

```python
if __name__ == "__main__":
    main()
```

It only starts if you run this file. If a test imports it, the menu doesn't open.

---

## 5. `Strings.py`: the phrase notebook

It keeps menu and console text, sorted into classes that work like drawers: `MainMenu`, `CreateDirs`, `Confidence`, `ExtractData`, `ProcessBatch`, `RealtimeDetection` and `Exit`.

```python
INPUT_OPTION = "Ingrese su opción ({}-{}): "
```

The braces `{}` are blanks. `App.py` fills them with `.format(1, 8)`, which gives "Ingrese su opción (1-8): ".

`WELCOME_MESSAGE` is the greeting. It is shown once, before the menu, so the links aren't repeated on every round.

**Why keep the text apart?** To fix a sentence without touching the logic. Some messages are still written directly in other files, such as `TrainingLSTM.py`.

---

## 6. `CreateProjectDirsCommand.py`: the empty boxes

It prepares the folders before you start. `execute` calls three helpers:

| Helper | What it creates |
|---|---|
| `_create_mp_data_dirs` | `MP_Data/HOLA/0`, `MP_Data/HOLA/1`, … one per sequence |
| `_create_video_dirs` | `Test_Videos/HOLA`, … one per sign |
| `_create_unedited_video_dir` | `Unedited_videos/HOLA`, … one per sign |

```python
for action in self.signs:
    for sequence in range(self.repetitions):
        folder_path = self.mp_data_path / action / str(sequence)
        folder_path.mkdir(parents=True, exist_ok=True)
```

It is a loop inside a loop: for **each sign** and **each sequence number**, it creates a folder. With 12 signs and 100 sequences, that makes 1200.

- `parents=True`: also creates the folders above it if they are missing.
- `exist_ok=True`: if it already exists, nothing happens. That is why you can repeat option 1 without losing data.

---

## 7. `Utilities.py`: the toolbox

Small functions used by other files. They are `@staticmethod`: you use them without building an object, like a hammer you take straight from the box.

```python
SOURCE_FILE = "source.json"  # in each sequence folder: the video and signer it was extracted from
```

The name lives in one place because one file writes it (`DataExtraction`) and another reads it (`DataLabelling`). That way they can't disagree.

- **`get_video_paths`**: you give it a folder and it returns its `.mp4`, `.avi` and `.mov` videos. If you give it a single file, it returns a list with that file. `.lower()` makes `.MP4` count too.
- **`get_video_by_action`**: returns a dictionary like `{"HOLA": [videos...]}`. With `actions`, it ignores the folders of signs you didn't choose. That way one collection of videos works for several experiments.
- **`random_augmentation`**: changes the brightness a little at random. **Nobody uses it today.**
- **`setup_logging`**: opens the diary. `basicConfig` only obeys the first time. That is why `App.py` calls it before anyone else, with the right path, and later calls don't change the file.
- **`get_last_successful_keypoints`**: watches a whole video and remembers the dots of the last frame where it found something. Option 4 uses it to answer "does MediaPipe see anything in this video?" without saving anything.

---

## 8. `MediapipeHolistic.py`: connect the dots

It turns one photo into **1662 numbers**. It is the most important translation in the project.

### `__init__`: turn the machine on

It prepares MediaPipe's Holistic model, which looks for the body, face and hands at the same time.

- `min_detection_confidence`: how sure it must be to say "there is a person here".
- `min_tracking_confidence`: how sure it must be to keep following the same dots in the next frame.

### `process_frame`: a photo goes in, numbers come out

```python
frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
frame_rgb.flags.writeable = False
results = self.holistic.process(frame_rgb)
frame_rgb.flags.writeable = True
processed_frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
```

| Line | What it does |
|---|---|
| 1 | OpenCV stores colors as blue-green-red, and MediaPipe expects red-green-blue. This swaps the order. |
| 2 | Makes the photo read-only. MediaPipe can then use it without copying it, which is faster. |
| 3 | Looks for the dots. |
| 4 | Allows writing on the photo again. |
| 5 | Puts the colors back in OpenCV's order so it can be shown. |

Then it draws the dots if asked, extracts the numbers, and returns three things: the photo, the numbers and whether it found anything.

### `_draw_landmarks`: draw

It draws the face, body, left hand and right hand, only if they were found. This is for people to look at: the model doesn't learn from the drawing.

### `_extract_keypoints`: the list of 1662 numbers

| Part | Dots | Numbers per dot | Total |
|---|---:|---:|---:|
| Body | 33 | 4 (`x`, `y`, `z`, visibility) | 132 |
| Face | 468 | 3 (`x`, `y`, `z`) | 1404 |
| Left hand | 21 | 3 | 63 |
| Right hand | 21 | 3 | 63 |
| **Total** | | | **1662** |

- `.flatten()` takes the table of dots and stretches it into a single row.
- If a part is missing, such as a hand outside the photo, it is filled with zeros: `np.zeros(21 * 3)`.
- `np.concatenate([pose, face, left_hand, right_hand])` joins the parts, always in the same order.

**Why zeros instead of skipping the part?** Because the model expects every number to always be in its seat. If we removed a hand, everything after it would shift.

**Why does the order matter?** The model doesn't know that "this number is a finger". It only learns what happens in each position. If you change the order, you must extract the data and train again.

### Normalizing: so it doesn't matter where you are

If you move closer to the camera, your hand looks bigger, but the sign is the same. Normalizing removes part of that difference.

**Body, with the shoulders as a ruler:**

```python
center = (left_shoulder + right_shoulder) / 2
shoulder_distance = np.linalg.norm(left_shoulder - right_shoulder)
```

1. It finds the middle point between the shoulders (dots 11 and 12) and calls it "zero".
2. It measures the distance between the shoulders and calls it "one".
3. It expresses the other dots with that ruler: `(point - center) / (shoulder_distance + 1e-6)`.
4. It copies the visibility unchanged, because it isn't a position.

That explains `11 * 4`: each body dot takes 4 numbers, so dot 11 starts at position 44.

**Hands, with the wrist as the center:** zero is the wrist (dot 0), and the size is the distance to the tip of the middle finger (dot 12).

**What does `+ 1e-6` do?** It adds almost nothing. It avoids dividing by zero if two dots land in the same place.

**The face is not normalized.** Its numbers still depend on where you are in the image.

### `__enter__` and `__exit__`

They make it possible to write `with MediapipeHolistic(...) as holistic:`. On the way out, `close()` turns the machine off and frees the memory, even if there was an error.

---

## 9. `VideoBatchProcessor.py`: the one who hands out the work

It doesn't extract dots. It decides **which videos** are processed and who gets them.

- **`_videos_by_action`**: gathers the videos of the chosen signs and warns about the ones that have none. It warns but doesn't stop: you may want to work with the signs that do have videos.
- **`extract_single_path`** (option 3 → 1): processes the video you gave it.
- **`extract_parent_path`** (option 3 → 2): goes through the signs and hands over the **whole folder** of each one, so `DataExtractor` can share the sequences among all its videos.
- **`train`** (option 4): only checks that MediaPipe detects something. **Despite its name, it doesn't train.**

`time.perf_counter()` works like a stopwatch: look at it at the start, look at it at the end, and subtract.

---

## 10. `DataExtraction.py`: from video to numbers

It turns videos into `.npy` files.

### Constants

```python
KEYPOINT_SIZE = 1662  # pose 33*4 + face 468*3 + hands 2*21*3, same as MediapipeHolistic's empty keypoints
# shortcut: 30% picked without measuring real data, tune once we know typical miss rates
MAX_MISSING_RATIO = 0.3  # a sequence with more empty frames than this is dropped
```

If more than 30% of the frames are empty, the sequence is dropped. With 30 frames, up to 9 empty ones are accepted. The comment is honest: the 30% was picked without measuring it on real data.

### `_clear_sequence`: wipe the board

It deletes the earlier numbers and source but keeps the folder. **Why?** So today's frames don't get mixed with old ones.

### `_write_source`: where did it come from?

```python
signer = re.search(r"\(([^\W\d_]+)\)", video.stem)  # HOLA1(YO).mp4; letters only, "HOLA (1).mp4" is a copy
```

It looks for letters between parentheses in the video's name:

- `HOLA1(YO).mp4` → the person is `YO`.
- `HOLA (1).mp4` → nobody. Windows adds `(1)` to copies; it isn't a person.

The result is saved in `source.json`. Later it makes a fair split possible.

### `process_video`: the whole job

**Step 1: which videos and which sign?**

```python
action = video_path.name.upper()
video_files = (video_files * ((self.repetitions // len(video_files)) + 1))[
    : self.repetitions
]  # Here we ensure that we have enough videos to process the required repetitions
```

If you give it a **folder**, the sign is the folder's name. With 3 videos and 100 repetitions, it repeats the list (1, 2, 3, 1, 2, 3, …) and cuts it at 100.

If you give it a **file**, it uses that video for every repetition and looks for the sign in the name. It keeps the first sign in the list that appears in the name. [There is a trap here](#16-known-limits).

**Step 2: open the video.** If it doesn't open, it clears that sequence, counts it as dropped and moves on to the next one.

**Step 3: pick the frames.**

```python
frame_indices = np.linspace(
    0, total_frames - 1, self.frames_per_sequence, dtype=int
)  # Here we select the frames to process from the video
```

`linspace` spreads the frames evenly, from the first to the last. It is like cutting a loaf of bread into 30 equal slices. **Why?** Videos have different lengths, but the model always needs the same amount. If the video is very short, some frames repeat and a warning is shown.

**Step 4: process each frame.**

1. `cap.set(...)` jumps to the chosen frame and `cap.read()` reads it.
2. If it can't be read, it saves zeros and adds one to `missing`.
3. If it can, `holistic.process_frame` gets the numbers.
4. `cv2.imshow` shows the drawing, and `cv2.waitKey(1)` gives the window time to update.
5. It saves the numbers in `0.npy`, `1.npy`, … If nobody was found, they are zeros and `missing` goes up too.

**Why save zeros instead of skipping the frame?** So every sequence always has all its files.

```python
# never mirror the frame: live detection doesn't, and it would swap the hands
```

**Decision: no mirror.** A mirror swaps the left hand and the right hand. Training and the camera must see the same thing.

**Step 5: keep or drop.** If too many frames were missing, it wipes the sequence. If not, it counts it as saved. Then it waits one second (`time.sleep(1)`) and continues. At the end it shows how many it saved and how many it dropped.

---

## 11. `DataLabelling.py`: labels and three piles

### `__init__`

```python
self.label_map = {label: num for num, label in enumerate(self.signs)}
```

It gives each sign a number: `{"HOLA": 0, "ADIOS": 1, ...}`. The model doesn't work with words.

### `label_data`: gather and label

For each sign and each sequence:

1. If the folder doesn't exist, it skips it.
2. If any frame is missing, it skips the **whole** sequence. A shorter row would break the table.
3. It loads the frames, writes down the label and reads `source.json`.

Two tables come out:

- **X**, the questions: `(sequences, 30, 1662)`.
- **Y**, the answers: `(sequences, number of signs)`.

`to_categorical` writes each answer as a row of switches with only one turned on. With three signs, the second one is `[0, 1, 0]`. **Why not just use 0, 1, 2?** Because the model could think sign 2 is "more" than sign 1. Switches have no such order.

`num_classes=len(self.signs)` keeps one column per sign, even if one ended up with no data.

### `split_data`: three piles

| Pile | What for | At school |
|---|---|---|
| **Training** (about 70%) | learning | the class exercises |
| **Validation** (about 15%) | deciding when to stop | the practice exam |
| **Test** (about 15%) | the final grade | the real exam |

**The most important decision in this file: no cheating.** Extraction repeats the videos, so many sequences are almost identical. If one copy is in the exercises and another in the exam, the robot gets a good grade from memory. That is why all the copies stay together:

```python
by_signer = None not in signers and len(signers) >= 3
```

- **By person**, if the person in every video is known and there are at least 3. This is the hardest exam: it uses someone the robot has never seen.
- **By video**, in every other case. It goes sign by sign, because two signs can have a video with the same name.

**Why 3?** Because there are three piles, and each one needs at least one group.

### `_split_groups`: the dealer

- `GroupShuffleSplit` shuffles the **groups**, not the sequences, and never breaks a group apart.
- It takes the test pile first and then takes validation from what is left. That is why it computes `val_size / (1 - test_size)`: 15% of the total is roughly 17.6% of the remaining 85%.
- `random_state=42` makes the shuffle come out the same every time. There is nothing magic about 42: it just has to stay the same.
- With fewer than 3 groups, everything goes to training.

`split_data` stops with a message if there is no data, if it doesn't know which video the data came from, or if there isn't enough for a test. It also records in `self.splits` which pile each sequence went to, and warns if a sign is missing from one.

---

## 12. `TrainingLSTM.py`: the school

### `build_model`: the submenu

It prepares `TensorBoard`, which draws the progress, and shows five options:

| Option | What it does |
|---|---|
| 1 | Trains |
| 2 | Compares each prediction with the right answer |
| 3 | Saves the model |
| 4 | Shows the grades |
| 5 | Exits |

Options 2, 3 and 4 don't work until you train: you can't grade someone who hasn't studied.

### `option1`: study

**Two helpers watch** the validation error (`val_loss`):

```python
es = EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)
```

- **`EarlyStopping`**: after 20 epochs without improvement, it stops and brings back the best version. That is why 2000 epochs is a maximum and not an obligation.
- **`ReduceLROnPlateau`**: after 5 epochs without improvement, it halves the learning steps. It is like walking more slowly when you are almost there.

5 is smaller than 20 on purpose: it tries going slower first and only gives up if that doesn't help either.

**The brain, layer by layer:**

| Layer | What it does |
|---|---|
| `LSTM(64, return_sequences=True)` | Looks at the frames in order and takes notes on **each** one. |
| `LSTM(64, return_sequences=True)` | Reads those notes and takes better ones. |
| `LSTM(32, return_sequences=False)` | Sums up the whole sign in 32 numbers. |
| `Dense(32, relu)` and `Dense(16, relu)` | Think about the summary. |
| `Dense(len(self.signs), softmax)` | Gives one probability per sign. Together they add up to 1. |

There are more helpers between the layers:

- **`BatchNormalization`** (after each LSTM): keeps the numbers in a comfortable range so learning is steadier.
- **`Dropout(0.3)`**: while studying, it turns off 3 out of every 10 signals at random. That way nobody depends on a single trick, and memorizing is harder.
- **`recurrent_dropout=0.2`**: the same idea, inside the LSTM's memory.

**Why an LSTM?** A sign is movement. A single photo doesn't tell you whether the hand is going up or down, but frames in order do.

```python
input_shape = (self.frames, np.shape(x_train)[-1])
```

The input shape comes from the data and not from a hand-written `1662`. That way it can't contradict the data.

**Compiling** means deciding how to learn:

- `Adam(learning_rate=9e-4)`: the method that turns the knobs, in steps of 0.0009.
- `categorical_crossentropy`: the penalty for mistakes. Being wrong and very sure costs more.
- `categorical_accuracy`: the percentage of right answers, for us people to read.

**Training** is `model.fit`. Afterwards, `model.evaluate` gives the exam with the test pile.

**Decision: store the results in `self` only at the end.** During training everything stays in local variables. If something fails, the previous model is still intact.

### `_evaluate`: the grades

| Grade | The question it answers |
|---|---|
| `accuracy` | How many did it get right overall? |
| `top3_accuracy` | Was the right one among its three favorites? |
| `macro_f1` | Does it do well on every sign, or only on those with more examples? |
| `per_sign` | How does it do on each sign? |
| `confusion_matrix` | Which sign does it confuse with which? |

`np.argmax` returns the position of the largest number, in other words, the favorite sign.

`present` includes only the signs that were tested or predicted. Otherwise a sign without examples would count as zero and lower the grade for no reason.

### `option3`: save the model with its answer key

It saves the model and three JSON files next to it: `.labels.json`, `.splits.json` and `.metrics.json`.

```python
labels = {"signs": list(self.signs), "frames": self.input_shape[0], "feature_dim": int(self.input_shape[1])}
```

**Why is `.labels.json` needed?** The model only says "output 3 won". This file says that 3 is "POR FAVOR". Without it, changing the list of signs in the code would make the robot say the wrong words **without any error**.

---

## 13. `RealtimePrediction.py`: the live exam

### `__init__`

It prepares three lists: `sequence` (the latest frames), `predictions` (the latest answers) and `sentence` (the accepted signs). `treshold = 0.7` is the minimum confidence for accepting a sign. `colors` holds the colors of the bars.

### Before opening the camera

1. Does the model exist?
2. Can it be loaded?
3. Do its labels exist and match it?

If anything fails, `_abort` shows the error, writes it down and stops. **Why before?** So nobody's camera is turned on for nothing.

`load_labels` compares two things: that there is one sign per model output, and that the number of frames and numbers match. It is checking that the key belongs to that lock.

### The camera loop

`cv2.VideoCapture(0)` opens the first camera. Then, for each frame:

**1. Get the dots** with the same `process_frame` used in extraction.

**2. Keep the latest frames.**

```python
self.sequence.append(keypoints)
self.sequence = self.sequence[-self.frames :]
```

It is like a line with room for only 30: a new one comes in and the oldest one leaves. If nobody is detected, that frame doesn't get in, but the image **is** still shown. Otherwise the window wouldn't open until someone appeared, and you couldn't close it with `q`.

**3. Predict**, once there are 30 frames.

- `np.expand_dims(self.sequence, axis=0)` puts the sequence in a box, because Keras expects a group of sequences even when there is only one.
- `[0]` takes the only answer out of that box.

**4. Don't believe the first answer.**

```python
most_common = np.argmax(np.bincount(self.predictions[-10:]))
```

`bincount` counts the votes of the last 10 predictions. A sign is added to the sentence only if:

- it has the most votes,
- the confidence is higher than 0.7, and
- it isn't the same as the last one in the sentence.

**Why?** The robot gives its opinion many times per second and sometimes hesitates. Voting keeps the signs from flickering. The last rule avoids writing "HOLA HOLA HOLA" while you hold the same sign.

**5. Draw.** It shows up to 5 signs at the top and one probability bar per sign (`visualize`).

**6. Exit** if you press `q`. `cv2.waitKey(10) & 0xFF` reads the key and keeps only the part that identifies it.

**Privacy decision:** recognized signs are shown but **not written to `app.log`**. What a person says belongs to them.

---

## 14. `VideoEditor.py`: the empty room

```python
def get_video_by_name():
    return True
```

This is the place reserved for option 2, editing and trimming videos. Today it does nothing, and nobody calls it.

---

## 15. The tests

The tests in `tests/` are inspectors that check the code without a camera, real videos or real training. They use **stubs**: actors that pretend to be the camera or MediaPipe.

| File | What it guards |
|---|---|
| `test_data_extraction.py` | Videos are shared out properly and nobody uses a mirror |
| `test_issue5.py` | `config.json`, the chosen signs and the website link |
| `test_issue17.py` | The submenus don't crash on bad paths |
| `test_issue19.py` | Frames without detection leave no gaps |
| `test_issue20.py` | The training submenu |
| `test_issue21.py` | The model and its labels go together |
| `test_issue24.py` | No video or person is in two piles |
| `test_issue71.py` | Workspace security, log privacy and CI |
| `test_realtime_window.py` | The window opens and closes even with nobody there |
| `test_repo_hygiene.py` | No videos or models in git, and no TensorFlow imports |

```bash
uv run python -m unittest discover -s tests
```

---

## 16. Known limits

A good technical review also tells you what isn't perfect. This is what the code shows today.

**They can affect the data or the predictions**

1. **`BUENO1.mp4` is mistaken for `NO`** in option 3 → 1. The code looks for the sign's name inside the file name, and "BUE**NO**" contains "NO", which comes earlier in the list. The data would be saved in the `NO` folder and replace what was there. Option 3 → 2 doesn't have this problem, because it uses the folder name.
2. **Option 3 → 1 replaces the whole sign.** It fills all of the sign's sequences with that single video.
3. **The pace differs between videos and the camera.** Extraction spreads 30 frames over the whole video. The camera uses the last 30 frames in a row. If the video is much longer than those 30 frames, the movement is seen at a different speed.
4. **Frames without detection are treated differently.** Extraction saves them as zeros. Live detection skips them.
5. **The face isn't normalized**, so the person's position in the image still has an influence.
6. **MediaPipe's memory carries over from one video to the next**, because extraction uses the same object for all of a sign's sequences.

**They affect convenience**

7. **The one-second pause per sequence** adds about 20 minutes with 12 signs and 100 sequences.
8. **The bars of the last signs may fall outside the image.** Each one takes 40 pixels, and 12 don't fit on a camera that is 480 pixels tall.
9. **You can't repeat a sign twice in a row** in the live sentence.

**Code that isn't used today:** `random_augmentation`, `cmd_video_editing_placeholder` and `get_video_by_name`.

---

## The five rules to remember

1. **Training and the camera must see the same thing.**
2. **The model and its `.labels.json` always travel together.**
3. **Everything lives in the workspace.**
4. **Sign videos are personal data.** They don't leave your computer or go into git.
5. **If the keypoints change**, extract again (option 3), then train and save again (option 6). If only the model changes, training and saving is enough.
