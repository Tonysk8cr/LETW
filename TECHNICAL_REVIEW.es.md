# Technical review de LEALE

[![en](https://img.shields.io/badge/lang-en-red.svg)](TECHNICAL_REVIEW.md)

Este documento explica el código de LEALE **paso a paso y decisión por decisión**, con palabras sencillas. No necesitas saber de inteligencia artificial para leerlo.

- Para instalar y usar LEALE, lee el [README](README.es.md).
- Para conocer el proyecto, visita https://lealecr.com/.

**Cómo leerlo:** abre el archivo de `src/` que se explica y ponlo al lado. Los fragmentos son código real. Donde veas `...`, se omitió una parte. Las líneas que se repiten (imports, `print` y mensajes al registro) se explican una sola vez, en [Piezas que se repiten](#3-piezas-que-se-repiten).

## Contenido

1. [La historia completa](#1-la-historia-completa)
2. [Palabras nuevas](#2-palabras-nuevas)
3. [Piezas que se repiten](#3-piezas-que-se-repiten)
4. [`App.py`: la recepción](#4-apppy-la-recepción)
5. [`Strings.py`: el cuaderno de frases](#5-stringspy-el-cuaderno-de-frases)
6. [`CreateProjectDirsCommand.py`: las cajas vacías](#6-createprojectdirscommandpy-las-cajas-vacías)
7. [`Utilities.py`: la caja de herramientas](#7-utilitiespy-la-caja-de-herramientas)
8. [`MediapipeHolistic.py`: unir los puntos](#8-mediapipeholisticpy-unir-los-puntos)
9. [`VideoBatchProcessor.py`: el que reparte el trabajo](#9-videobatchprocessorpy-el-que-reparte-el-trabajo)
10. [`DataExtraction.py`: de video a números](#10-dataextractionpy-de-video-a-números)
11. [`DataLabelling.py`: etiquetas y tres montones](#11-datalabellingpy-etiquetas-y-tres-montones)
12. [`TrainingLSTM.py`: la escuela](#12-traininglstmpy-la-escuela)
13. [`RealtimePrediction.py`: el examen en vivo](#13-realtimepredictionpy-el-examen-en-vivo)
14. [`VideoEditor.py`: el cuarto vacío](#14-videoeditorpy-el-cuarto-vacío)
15. [Las pruebas](#15-las-pruebas)
16. [Límites conocidos](#16-límites-conocidos)

---

## 1. La historia completa

Imagina un robot que quiere aprender algunas señas de LESCO. El robot no entiende videos: **solo entiende números**. LEALE le ayuda así:

1. **Preparamos cajas**, una por cada seña.
2. **Grabamos videos** y los ponemos en su caja.
3. **Dibujamos puntos** sobre el cuerpo, la cara y las manos, como en los dibujos de "une los puntos". Anotamos dónde está cada punto. ¡Ya son números!
4. **Ponemos etiquetas**: "estos números son HOLA", "estos son GRACIAS".
5. **El robot estudia** muchos ejemplos hasta que encuentra lo que los distingue.
6. **Le hacemos un examen** con videos que nunca vio.
7. **Lo ponemos frente a la cámara**, y dice qué seña cree que ve.

```mermaid
flowchart TD
    A[Videos por seña] --> B[VideoBatchProcessor<br/>reparte los videos]
    B --> C[DataExtraction<br/>elige 30 cuadros]
    C --> D[MediapipeHolistic<br/>1662 números por cuadro]
    D --> E[(MP_Data<br/>archivos .npy)]
    E --> F[DataLabelling<br/>etiqueta y divide]
    F --> G[TrainingLSTM<br/>entrena y guarda]
    G --> H[(modelo .keras<br/>+ .labels.json)]
    H --> I[RealtimePrediction]
    J[Cámara] --> K[MediapipeHolistic] --> I
    I --> L[Seña en pantalla]
```

`MediapipeHolistic` aparece dos veces a propósito. Los videos y la cámara pasan por el mismo código, para que el robot vea en el examen el mismo tipo de números que estudió.

---

## 2. Palabras nuevas

| Palabra | Explicación sencilla |
|---|---|
| **Cuadro** (*frame*) | Una foto. Un video es un montón de fotos que pasan muy rápido. |
| **Punto clave** (*keypoint*) | Un punto del cuerpo, como la punta de un dedo, con su posición en números. |
| **Secuencia** | Un grupo de cuadros en orden. Por defecto son 30. Es "una repetición" de la seña. |
| **Modelo** | El cerebro del robot, guardado en un archivo. |
| **Red neuronal** | Muchas perillas pequeñas. Aprender es girarlas hasta acertar. |
| **LSTM** | Una red neuronal con memoria. Mira los cuadros en orden y recuerda los anteriores. |
| **Época** | Una lectura completa del libro de ejemplos. |
| **Sobreajuste** (*overfitting*) | Memorizar las respuestas en vez de entender la materia. |
| **Confianza** | Qué tan seguro está el robot, entre 0 (nada) y 1 (totalmente). |
| **Workspace** | La mochila de un experimento: sus videos, números, modelo y registro. |
| **`.npy`** | Un archivo que guarda una lista de números de NumPy. |
| **JSON** | Un archivo de texto con pares "nombre: valor", fácil de leer para personas y programas. |

---

## 3. Piezas que se repiten

Estas líneas aparecen en casi todos los archivos:

- **`import ...`**: pide prestadas herramientas. `cv2` (OpenCV) abre videos, la cámara y ventanas. `numpy` (`np`) trabaja con listas grandes de números. `keras` construye el cerebro. `mediapipe` encuentra los puntos del cuerpo. `Path` maneja rutas de archivos en Windows, macOS y Linux.
- **`print(...)`**: le habla a la persona que está usando el programa.
- **`self.logger.info(...)`, `.warning(...)` y `.error(...)`**: escriben en el diario `app.log`. Sirve para saber qué pasó cuando ya se cerró la pantalla. Por eso muchos mensajes aparecen dos veces en el código: uno para la pantalla y otro para el diario.
- **`class`**: el plano de un objeto. **`__init__`** es lo que se hace al construirlo: guardar en `self` lo que necesitará después.
- **`try` / `except`**: "intenta esto y, si algo sale mal, haz esto otro en vez de caerte".
- **`with ... as x`**: "usa esto y ciérralo siempre al terminar, aunque haya un error".

**Decisión: importar de `keras`, nunca de `tensorflow`.** Keras es como un control remoto universal: el mismo código funciona con TensorFlow, PyTorch o JAX. Una prueba automática vigila esta regla.

---

## 4. `App.py`: la recepción

Es la puerta de entrada. Pregunta qué quieres hacer y llama a quien sabe hacerlo. Casi no hace trabajo pesado.

### Dónde se guarda todo

```python
DEFAULT_WORKSPACE = Path(__file__).resolve().parents[1] / "workspace"  # used when --workspace is not given
```

- `__file__` es la ubicación de `App.py`.
- `.resolve()` la convierte en una dirección completa.
- `.parents[1]` sube dos escalones: de `src/App.py` a la carpeta del proyecto.
- `/ "workspace"` agrega el nombre de la carpeta.

**¿Por qué así?** Para que LEALE encuentre sus cosas sin importar desde qué carpeta lo abras. Si la ruta fuera solo `"workspace"`, cambiaría según dónde estés parado.

### `Context`: la mochila

```python
@dataclass
class Context:
    DEFAULT_REPETITIONS = 100
    DEFAULT_FRAMES = 30
```

`Context` lleva toda la configuración: señas, cantidad de cuadros, rutas y confianza. `@dataclass` hace que Python escriba el `__init__` por nosotros.

| Valor por defecto | Qué significa |
|---|---|
| `DEFAULT_REPETITIONS = 100` | Se preparan 100 secuencias por seña. |
| `DEFAULT_FRAMES = 30` | Cada secuencia tiene 30 cuadros. |
| `DEFAULT_SIGNS` | Las 12 señas iniciales. |
| `DEFAULT_CONFIDENCE = 0.7` | MediaPipe debe estar al menos 70 % seguro. |
| `DEFAULT_EPOCHS = 2000` | El máximo de lecturas del libro. Casi siempre para antes. |
| `DEFAULT_MODEL_FILENAME` | Cómo se llama el archivo del modelo. |

```python
signs: list[str] = field(default_factory=lambda: list(Context.DEFAULT_SIGNS))
```

- `DEFAULT_SIGNS` es una **tupla**, una lista escrita con tinta: nadie puede cambiarla por accidente.
- `default_factory` fabrica una lista **nueva** para cada `Context`. Sin esto, dos mochilas podrían compartir la misma lista, y cambiar una cambiaría la otra.

`__str__` describe la mochila en una frase, que luego se escribe en el diario.

**¿Por qué una sola mochila?** Cada comando recibe `ctx` y toma lo que necesita. Así nadie inventa rutas por su cuenta.

### `_path_inside`: el guardia de la puerta

```python
if not isinstance(value, str):
    raise ValueError(f"{field_name} debe ser un texto con una ruta dentro del workspace")
...
pure = PureWindowsPath(value)
if pure.anchor or ".." in pure.parts or not (workspace / value).resolve().is_relative_to(workspace):
```

Un `config.json` puede venir de otra persona. Este guardia impide que mande a leer o escribir fuera del workspace:

1. **¿Es texto?** Si no, se rechaza.
2. **`pure.anchor`**: ¿empieza en una raíz, como `C:\`, `/` o una dirección de red? Se rechaza.
3. **`".." in pure.parts`**: `..` significa "sube una carpeta". Se rechaza.
4. **`.resolve().is_relative_to(workspace)`**: sigue los enlaces y comprueba que el destino real siga adentro.

**¿Por qué `PureWindowsPath` aunque uses Linux?** Porque entiende `/` y también `\`. Así el mismo archivo se revisa igual en todos los sistemas.

**¿Por qué en ese orden?** `resolve()` podría intentar conectarse a una dirección de red. Por eso las revisiones que solo miran el texto van primero. Python deja de evaluar un `or` en cuanto encuentra una respuesta verdadera.

### `load_workspace`: leer las instrucciones

Lee `config.json` y arma la mochila:

1. **Busca el archivo.** Si no existe, lo dice.
2. **Lo lee como JSON.** Si está mal escrito, explica el error.
3. **Comprueba que sea un objeto** (`{...}`), y que cada sección también lo sea.
4. **Revisa las señas.** Debe haber al menos una y todas deben ser texto.
5. **Limpia las señas.** `s.strip().upper()` quita espacios de los extremos y pasa a mayúsculas, porque las carpetas se comparan en mayúsculas.
6. **Revisa que cada seña sirva como nombre de carpeta.** `HOLA/ADIOS` o `..` no sirven.
7. **Revisa los números.**
8. **Arma el `Context`** y pasa cada ruta por `_path_inside`.

```python
if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
    raise ValueError(f"{name} debe ser un entero positivo")
```

**¿Por qué se revisa `bool`?** Una rareza de Python: `True` cuenta como el número 1. Sin esta revisión, `"epochs": true` se aceptaría como una época.

**Decisión: usar valores por defecto si falta un campo, pero detenerse si un campo está mal.** Lo que falta se puede completar sin problema. Lo que está mal probablemente es un error de quien lo escribió, y es mejor avisar al inicio que después de horas de entrenamiento.

### `_get_user_confidence`: "¿qué tan seguro?"

Pregunta un número entre 0 y 1. Si escribes letras, nada o un número fuera del rango, usa el valor por defecto y te lo dice. `float(user_input)` convierte el texto en número y, si no puede, lanza el `ValueError` que se atrapa abajo.

### Los comandos `cmd_*`

Cada opción del menú tiene su función. Todas devuelven `True` ("sigue mostrando el menú"), menos `cmd_exit_program`, que devuelve `False` ("terminamos").

| Opción | Función | Llama a |
|---|---|---|
| 1 | `cmd_create_project_directories` | `CreateProjectDirsCommand` |
| 2 | *(una función que no hace nada)* | nadie, todavía |
| 3 | `cmd_extract_data_from_videos` | `VideoBatchProcessor` |
| 4 | `cmd_process_video_batch` | `VideoBatchProcessor` |
| 5 | `cmd_label_and_split_data` | `DataLabelling` |
| 6 | `cmd_train_lstm_model` | `TrainingLSTM` |
| 7 | `cmd_run_realtime_detection` | `RealtimeDetection` |
| 8 | `cmd_exit_program` | nadie |

Detalles que importan:

- `_create_video_processor` evita repetir los mismos seis argumentos en las opciones 3 y 4.
- En "un video específico", `.strip('"')` quita las comillas que Windows agrega al copiar una ruta.
- Las opciones 3 y 4 atrapan los errores para que un video dañado no cierre todo el programa.
- La opción 5 **revisa** los datos y muestra la división, pero no guarda el resultado. La opción 6 vuelve a dividir por su cuenta.

### `main`: el orden del arranque

1. `argparse` lee si escribiste `--workspace`.
2. **Con `--workspace`:** abre el diario en esa carpeta y carga `config.json`. Si algo está mal, `SystemExit` termina con un mensaje claro.
3. **Sin `--workspace`:** crea `workspace/` si falta y usa los valores por defecto.
4. Muestra la bienvenida, con el repositorio y https://lealecr.com/.
5. Repite el menú hasta que elijas salir.

```python
for i, (desc, _) in enumerate(menu_items, 1):
    print(f"{i}. {desc}")
```

`enumerate(menu_items, 1)` cuenta desde 1, porque las personas contamos desde 1. Las listas de Python cuentan desde 0, y por eso después se resta uno:

```python
choice_idx = int(user_choice) - 1
if not (0 <= choice_idx < len(menu_items)):
```

**¿Por qué el menú es una lista de pares (texto, función)?** Para agregar una opción basta con agregar un par. Los números y el rango permitido se ajustan solos.

**¿Por qué `lambda:`?** Es una nota que dice "haz esto **cuando te lo pida**". Sin `lambda`, Python ejecutaría todas las opciones al construir la lista.

```python
if __name__ == "__main__":
    main()
```

Arranca solo si ejecutas este archivo. Si una prueba lo importa, no abre el menú.

---

## 5. `Strings.py`: el cuaderno de frases

Guarda textos del menú y de la consola, ordenados en clases que funcionan como cajones: `MainMenu`, `CreateDirs`, `Confidence`, `ExtractData`, `ProcessBatch`, `RealtimeDetection` y `Exit`.

```python
INPUT_OPTION = "Ingrese su opción ({}-{}): "
```

Las llaves `{}` son espacios en blanco. `App.py` los llena con `.format(1, 8)` y queda "Ingrese su opción (1-8): ".

`WELCOME_MESSAGE` es el saludo inicial. Sale una sola vez, antes del menú, para no repetir los enlaces en cada vuelta.

**¿Por qué separar los textos?** Para corregir una frase sin tocar la lógica. Aún hay mensajes escritos directamente en otros archivos, como `TrainingLSTM.py`.

---

## 6. `CreateProjectDirsCommand.py`: las cajas vacías

Prepara las carpetas antes de empezar. `execute` llama a tres ayudantes:

| Ayudante | Qué crea |
|---|---|
| `_create_mp_data_dirs` | `MP_Data/HOLA/0`, `MP_Data/HOLA/1`, … una por secuencia |
| `_create_video_dirs` | `Test_Videos/HOLA`, … una por seña |
| `_create_unedited_video_dir` | `Unedited_videos/HOLA`, … una por seña |

```python
for action in self.signs:
    for sequence in range(self.repetitions):
        folder_path = self.mp_data_path / action / str(sequence)
        folder_path.mkdir(parents=True, exist_ok=True)
```

Es un ciclo dentro de otro: para **cada seña** y para **cada número de secuencia**, crea una carpeta. Con 12 señas y 100 secuencias son 1200.

- `parents=True`: crea también las carpetas de arriba si faltan.
- `exist_ok=True`: si ya existe, no pasa nada. Por eso puedes repetir la opción 1 sin perder datos.

---

## 7. `Utilities.py`: la caja de herramientas

Funciones pequeñas que usan otros archivos. Son `@staticmethod`: se usan sin construir un objeto, como un martillo que tomas directamente de la caja.

```python
SOURCE_FILE = "source.json"  # in each sequence folder: the video and signer it was extracted from
```

El nombre está en un solo lugar porque un archivo lo escribe (`DataExtraction`) y otro lo lee (`DataLabelling`). Así no pueden desacordarse.

- **`get_video_paths`**: le das una carpeta y devuelve sus videos `.mp4`, `.avi` y `.mov`. Si le das un solo archivo, devuelve una lista con ese archivo. `.lower()` hace que `.MP4` también cuente.
- **`get_video_by_action`**: devuelve un diccionario como `{"HOLA": [videos...]}`. Con `actions`, ignora las carpetas de señas que no elegiste. Así una misma colección de videos sirve para varios experimentos.
- **`random_augmentation`**: cambia un poco el brillo al azar. **Hoy nadie la usa.**
- **`setup_logging`**: abre el diario. `basicConfig` solo obedece la primera vez. Por eso `App.py` la llama antes que nadie, con la ruta correcta, y las llamadas siguientes no cambian el archivo.
- **`get_last_successful_keypoints`**: mira un video completo y recuerda los puntos del último cuadro donde encontró algo. La opción 4 la usa para responder "¿MediaPipe ve algo en este video?" sin guardar nada.

---

## 8. `MediapipeHolistic.py`: unir los puntos

Convierte una foto en **1662 números**. Es la traducción más importante del proyecto.

### `__init__`: prender la máquina

Prepara el modelo Holistic de MediaPipe, que busca cuerpo, cara y manos al mismo tiempo.

- `min_detection_confidence`: qué tan seguro debe estar para decir "aquí hay una persona".
- `min_tracking_confidence`: qué tan seguro debe estar para seguir los mismos puntos en el cuadro siguiente.

### `process_frame`: una foto entra, números salen

```python
frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
frame_rgb.flags.writeable = False
results = self.holistic.process(frame_rgb)
frame_rgb.flags.writeable = True
processed_frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
```

| Línea | Qué hace |
|---|---|
| 1 | OpenCV guarda los colores como azul-verde-rojo, y MediaPipe espera rojo-verde-azul. Los cambia de orden. |
| 2 | Pone la foto en "solo lectura". Así MediaPipe puede usarla sin copiarla, y es más rápido. |
| 3 | Busca los puntos. |
| 4 | Permite escribir de nuevo sobre la foto. |
| 5 | Devuelve los colores al orden de OpenCV para poder mostrarla. |

Después dibuja los puntos si se lo pidieron, extrae los números y devuelve tres cosas: la foto, los números y si encontró algo.

### `_draw_landmarks`: dibujar

Dibuja cara, cuerpo, mano izquierda y mano derecha, solo si aparecieron. Es para que las personas lo vean: el modelo no aprende del dibujo.

### `_extract_keypoints`: la lista de 1662 números

| Parte | Puntos | Números por punto | Total |
|---|---:|---:|---:|
| Cuerpo | 33 | 4 (`x`, `y`, `z`, visibilidad) | 132 |
| Cara | 468 | 3 (`x`, `y`, `z`) | 1404 |
| Mano izquierda | 21 | 3 | 63 |
| Mano derecha | 21 | 3 | 63 |
| **Total** | | | **1662** |

- `.flatten()` toma la tabla de puntos y la estira en una sola fila.
- Si falta una parte, como una mano fuera de la foto, se llena con ceros: `np.zeros(21 * 3)`.
- `np.concatenate([pose, face, left_hand, right_hand])` pega las partes, siempre en el mismo orden.

**¿Por qué ceros y no saltarse la parte?** Porque el modelo espera que cada número esté siempre en su asiento. Si quitáramos una mano, todo lo que sigue se correría de lugar.

**¿Por qué importa el orden?** El modelo no sabe que "este número es un dedo". Solo aprende qué pasa en cada posición. Si cambias el orden, debes extraer los datos y entrenar de nuevo.

### Normalizar: que no importe dónde estás

Si te acercas a la cámara, tu mano se ve más grande, pero la seña es la misma. Normalizar quita parte de esa diferencia.

**Cuerpo, con los hombros como regla:**

```python
center = (left_shoulder + right_shoulder) / 2
shoulder_distance = np.linalg.norm(left_shoulder - right_shoulder)
```

1. Busca el punto medio entre los hombros (puntos 11 y 12) y lo llama "cero".
2. Mide la distancia entre los hombros y la llama "uno".
3. Expresa los demás puntos con esa regla: `(point - center) / (shoulder_distance + 1e-6)`.
4. Copia la visibilidad sin cambiarla, porque no es una posición.

Por eso `11 * 4`: cada punto del cuerpo ocupa 4 números, así que el punto 11 empieza en la posición 44.

**Manos, con la muñeca como centro:** el cero es la muñeca (punto 0) y el tamaño es la distancia hasta la punta del dedo medio (punto 12).

**¿Qué hace `+ 1e-6`?** Suma casi nada. Evita dividir entre cero si dos puntos caen en el mismo lugar.

**La cara no se normaliza.** Sus números todavía dependen de en qué parte de la imagen estés.

### `__enter__` y `__exit__`

Permiten escribir `with MediapipeHolistic(...) as holistic:`. Al salir, `close()` apaga la máquina y libera la memoria, incluso si hubo un error.

---

## 9. `VideoBatchProcessor.py`: el que reparte el trabajo

No extrae puntos. Decide **qué videos** se procesan y a quién se los da.

- **`_videos_by_action`**: junta los videos de las señas elegidas y avisa cuáles no tienen. Avisa, pero no se detiene: tal vez quieras trabajar con las que sí tienen.
- **`extract_single_path`** (opción 3 → 1): procesa el video que indicaste.
- **`extract_parent_path`** (opción 3 → 2): recorre las señas y entrega la **carpeta completa** de cada una, para que `DataExtractor` reparta las secuencias entre todos sus videos.
- **`train`** (opción 4): solo revisa que MediaPipe detecte algo. **A pesar del nombre, no entrena.**

`time.perf_counter()` funciona como un cronómetro: se mira al empezar, se mira al terminar y se resta.

---

## 10. `DataExtraction.py`: de video a números

Convierte videos en archivos `.npy`.

### Constantes

```python
KEYPOINT_SIZE = 1662  # pose 33*4 + face 468*3 + hands 2*21*3, same as MediapipeHolistic's empty keypoints
# shortcut: 30% picked without measuring real data, tune once we know typical miss rates
MAX_MISSING_RATIO = 0.3  # a sequence with more empty frames than this is dropped
```

Si más del 30 % de los cuadros están vacíos, la secuencia se descarta. Con 30 cuadros se aceptan hasta 9 vacíos. El comentario es honesto: el 30 % se eligió sin medirlo con datos reales.

### `_clear_sequence`: borrar la pizarra

Borra los números y la fuente anteriores, pero conserva la carpeta. **¿Por qué?** Para no mezclar cuadros de hoy con cuadros viejos.

### `_write_source`: ¿de dónde salió?

```python
signer = re.search(r"\(([^\W\d_]+)\)", video.stem)  # HOLA1(YO).mp4; letters only, "HOLA (1).mp4" is a copy
```

Busca letras entre paréntesis en el nombre del video:

- `HOLA1(YO).mp4` → la persona es `YO`.
- `HOLA (1).mp4` → nadie. El `(1)` es lo que Windows agrega a las copias, no una persona.

El resultado se guarda en `source.json`. Más adelante permite separar los datos con justicia.

### `process_video`: el trabajo completo

**Paso 1: ¿qué videos y qué seña?**

```python
action = video_path.name.upper()
video_files = (video_files * ((self.repetitions // len(video_files)) + 1))[
    : self.repetitions
]  # Here we ensure that we have enough videos to process the required repetitions
```

Si le das una **carpeta**, la seña es el nombre de la carpeta. Con 3 videos y 100 repeticiones, repite la lista (1, 2, 3, 1, 2, 3, …) y la corta en 100.

Si le das un **archivo**, usa ese video para todas las repeticiones y busca la seña en el nombre. Se queda con la primera seña de la lista que aparezca en el nombre. [Esto tiene una trampa](#16-límites-conocidos).

**Paso 2: abrir el video.** Si no abre, limpia esa secuencia, la cuenta como descartada y sigue con la próxima.

**Paso 3: elegir los cuadros.**

```python
frame_indices = np.linspace(
    0, total_frames - 1, self.frames_per_sequence, dtype=int
)  # Here we select the frames to process from the video
```

`linspace` reparte los cuadros de manera pareja, del primero al último. Es como cortar un pan en 30 rebanadas iguales. **¿Por qué?** Los videos duran distinto, pero el modelo siempre necesita la misma cantidad. Si el video es muy corto, algunos cuadros se repiten y sale una advertencia.

**Paso 4: procesar cada cuadro.**

1. `cap.set(...)` salta al cuadro elegido y `cap.read()` lo lee.
2. Si no se puede leer, guarda ceros y suma uno a `missing`.
3. Si se lee, `holistic.process_frame` saca los números.
4. `cv2.imshow` muestra el dibujo y `cv2.waitKey(1)` le da tiempo a la ventana para actualizarse.
5. Guarda los números en `0.npy`, `1.npy`, … Si no encontró a nadie, son ceros y también suma a `missing`.

**¿Por qué guardar ceros en vez de saltar el cuadro?** Para que cada secuencia tenga siempre todos sus archivos.

```python
# never mirror the frame: live detection doesn't, and it would swap the hands
```

**Decisión: no usar espejo.** Un espejo cambia la mano izquierda por la derecha. El entrenamiento y la cámara deben ver lo mismo.

**Paso 5: aprobar o descartar.** Si faltaron demasiados cuadros, borra la secuencia. Si no, la cuenta como guardada. Después espera un segundo (`time.sleep(1)`) y sigue. Al final muestra cuántas guardó y cuántas descartó.

---

## 11. `DataLabelling.py`: etiquetas y tres montones

### `__init__`

```python
self.label_map = {label: num for num, label in enumerate(self.signs)}
```

Le da un número a cada seña: `{"HOLA": 0, "ADIOS": 1, ...}`. El modelo no trabaja con palabras.

### `label_data`: juntar y etiquetar

Para cada seña y cada secuencia:

1. Si la carpeta no existe, la omite.
2. Si falta algún cuadro, omite **toda** la secuencia. Una fila más corta rompería la tabla.
3. Carga los cuadros, anota la etiqueta y lee `source.json`.

Salen dos tablas:

- **X**, las preguntas: `(secuencias, 30, 1662)`.
- **Y**, las respuestas: `(secuencias, cantidad de señas)`.

`to_categorical` escribe cada respuesta como una fila de interruptores con solo uno encendido. Con tres señas, la segunda es `[0, 1, 0]`. **¿Por qué no usar simplemente 0, 1, 2?** Porque el modelo podría creer que la seña 2 es "más" que la 1. Los interruptores no tienen ese orden.

`num_classes=len(self.signs)` conserva una columna por seña, aunque alguna se haya quedado sin datos.

### `split_data`: tres montones

| Montón | Para qué | En la escuela |
|---|---|---|
| **Entrenamiento** (cerca de 70 %) | aprender | los ejercicios de clase |
| **Validación** (cerca de 15 %) | decidir cuándo parar | el examen de práctica |
| **Prueba** (cerca de 15 %) | la nota final | el examen de verdad |

**La decisión más importante de este archivo: no hacer trampa.** La extracción repite los videos, así que muchas secuencias son casi iguales. Si una copia está en los ejercicios y otra en el examen, el robot saca buena nota por memoria. Por eso todas las copias van juntas:

```python
by_signer = None not in signers and len(signers) >= 3
```

- **Por persona**, si se conoce la persona de todos los videos y hay al menos 3. Es lo más exigente: el examen usa a alguien que el robot nunca vio.
- **Por video**, en los demás casos. Se hace seña por seña, porque dos señas pueden tener un video con el mismo nombre.

**¿Por qué 3?** Porque hay tres montones, y cada uno necesita al menos un grupo.

### `_split_groups`: el que reparte

- `GroupShuffleSplit` mezcla los **grupos**, no las secuencias, y nunca parte un grupo.
- Primero separa la prueba y luego saca la validación de lo que queda. Por eso calcula `val_size / (1 - test_size)`: el 15 % del total es más o menos el 17,6 % del 85 % que queda.
- `random_state=42` hace que la mezcla salga siempre igual. El 42 no es mágico: solo tiene que ser siempre el mismo.
- Con menos de 3 grupos, todo va a entrenamiento.

`split_data` se detiene con un mensaje si no hay datos, si no se sabe de qué video vienen o si no alcanza para hacer una prueba. También guarda en `self.splits` qué secuencia fue a cada montón, y avisa si a una seña le falta alguno.

---

## 12. `TrainingLSTM.py`: la escuela

### `build_model`: el submenú

Prepara `TensorBoard`, que dibuja el progreso, y muestra cinco opciones:

| Opción | Qué hace |
|---|---|
| 1 | Entrena |
| 2 | Compara cada predicción con la respuesta correcta |
| 3 | Guarda el modelo |
| 4 | Muestra las notas |
| 5 | Sale |

Las opciones 2, 3 y 4 no funcionan hasta entrenar: no se puede calificar a quien no ha estudiado.

### `option1`: estudiar

**Dos ayudantes vigilan** el error de validación (`val_loss`):

```python
es = EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)
```

- **`EarlyStopping`**: si pasan 20 épocas sin mejorar, para y recupera la mejor versión. Por eso 2000 épocas es un máximo y no una obligación.
- **`ReduceLROnPlateau`**: si pasan 5 épocas sin mejorar, reduce los pasos de aprendizaje a la mitad. Es como caminar más despacio cuando ya casi llegas.

5 es menor que 20 a propósito: primero prueba ir más despacio y, solo si tampoco sirve, se rinde.

**El cerebro, capa por capa:**

| Capa | Qué hace |
|---|---|
| `LSTM(64, return_sequences=True)` | Mira los cuadros en orden y toma notas de **cada** cuadro. |
| `LSTM(64, return_sequences=True)` | Lee esas notas y toma otras mejores. |
| `LSTM(32, return_sequences=False)` | Resume toda la seña en 32 números. |
| `Dense(32, relu)` y `Dense(16, relu)` | Piensan sobre el resumen. |
| `Dense(len(self.signs), softmax)` | Da una probabilidad por seña. Todas juntas suman 1. |

Entre las capas hay más ayudantes:

- **`BatchNormalization`** (después de cada LSTM): mantiene los números en un rango cómodo para que aprender sea más estable.
- **`Dropout(0.3)`**: durante el estudio apaga al azar 3 de cada 10 señales. Así nadie depende de un solo truco, y cuesta más memorizar.
- **`recurrent_dropout=0.2`**: la misma idea, dentro de la memoria de la LSTM.

**¿Por qué una LSTM?** Una seña es movimiento. Una sola foto no dice si la mano sube o baja, pero los cuadros en orden sí.

```python
input_shape = (self.frames, np.shape(x_train)[-1])
```

La forma de entrada sale de los datos y no de un `1662` escrito a mano. Así no puede contradecirlos.

**Compilar** es decidir cómo aprender:

- `Adam(learning_rate=9e-4)`: el método que gira las perillas, con pasos de 0,0009.
- `categorical_crossentropy`: el castigo por equivocarse. Equivocarse con mucha seguridad castiga más.
- `categorical_accuracy`: el porcentaje de aciertos, para que lo leamos las personas.

**Entrenar** es `model.fit`. Después, `model.evaluate` hace el examen con el montón de prueba.

**Decisión: guardar los resultados en `self` solo al final.** Durante el entrenamiento todo queda en variables locales. Si algo falla, el modelo anterior sigue intacto.

### `_evaluate`: las notas

| Nota | Pregunta que responde |
|---|---|
| `accuracy` | ¿Cuántas acertó de todas? |
| `top3_accuracy` | ¿Estaba la correcta entre sus tres favoritas? |
| `macro_f1` | ¿Le va bien en todas las señas, o solo en las que tienen más ejemplos? |
| `per_sign` | ¿Cómo le va en cada seña? |
| `confusion_matrix` | ¿Qué seña confunde con cuál? |

`np.argmax` devuelve la posición del número más grande, o sea, la seña favorita.

`present` incluye solo las señas que se probaron o se predijeron. Si no, una seña sin ejemplos contaría como cero y bajaría la nota sin razón.

### `option3`: guardar el modelo con su hoja de respuestas

Guarda el modelo y tres archivos JSON a su lado: `.labels.json`, `.splits.json` y `.metrics.json`.

```python
labels = {"signs": list(self.signs), "frames": self.input_shape[0], "feature_dim": int(self.input_shape[1])}
```

**¿Por qué hace falta `.labels.json`?** El modelo solo dice "la salida 3 ganó". Este archivo dice que la 3 es "POR FAVOR". Sin él, cambiar la lista de señas en el código haría que el robot dijera palabras equivocadas **sin dar ningún error**.

---

## 13. `RealtimePrediction.py`: el examen en vivo

### `__init__`

Prepara tres listas: `sequence` (los últimos cuadros), `predictions` (las últimas respuestas) y `sentence` (las señas aceptadas). `treshold = 0.7` es la seguridad mínima para aceptar una seña. `colors` tiene los colores de las barras.

### Antes de abrir la cámara

1. ¿Existe el modelo?
2. ¿Se puede cargar?
3. ¿Sus etiquetas existen y coinciden con él?

Si algo falla, `_abort` muestra el error, lo anota y termina. **¿Por qué antes?** Para no prender la cámara de alguien sin necesidad.

`load_labels` compara dos cosas: que haya una seña por cada salida del modelo, y que coincidan los cuadros y la cantidad de números. Es revisar que la llave sea de esa cerradura.

### El ciclo de la cámara

`cv2.VideoCapture(0)` abre la primera cámara. Luego, por cada cuadro:

**1. Sacar los puntos** con el mismo `process_frame` de la extracción.

**2. Guardar los últimos cuadros.**

```python
self.sequence.append(keypoints)
self.sequence = self.sequence[-self.frames :]
```

Es como una fila donde solo caben 30: entra uno nuevo y sale el más viejo. Si no se detecta a nadie, ese cuadro no entra, pero la imagen **sí** se muestra. Si no, la ventana no se abriría hasta que alguien apareciera, y no podrías cerrarla con `q`.

**3. Predecir**, cuando ya hay 30 cuadros.

- `np.expand_dims(self.sequence, axis=0)` pone la secuencia dentro de una caja, porque Keras espera un grupo de secuencias aunque solo haya una.
- `[0]` saca la única respuesta de esa caja.

**4. No creerle a la primera.**

```python
most_common = np.argmax(np.bincount(self.predictions[-10:]))
```

`bincount` cuenta los votos de las últimas 10 predicciones. Una seña se agrega a la frase solo si:

- es la más votada,
- la confianza es mayor que 0,7, y
- no es igual a la última de la frase.

**¿Por qué?** El robot opina muchas veces por segundo y a veces duda. Votar evita que las señas parpadeen. La última regla evita escribir "HOLA HOLA HOLA" mientras mantienes la misma seña.

**5. Dibujar.** Muestra hasta 5 señas arriba y una barra de probabilidad por seña (`visualize`).

**6. Salir** si presionas `q`. `cv2.waitKey(10) & 0xFF` lee la tecla y se queda solo con la parte que la identifica.

**Decisión de privacidad:** las señas reconocidas se muestran, pero **no se escriben en `app.log`**. Lo que una persona dice es suyo.

---

## 14. `VideoEditor.py`: el cuarto vacío

```python
def get_video_by_name():
    return True
```

Es el lugar reservado para la opción 2, editar y recortar videos. Hoy no hace nada y nadie lo llama.

---

## 15. Las pruebas

Las pruebas de `tests/` son inspectores que revisan el código sin cámara, sin videos reales y sin entrenar de verdad. Usan **dobles** (*stubs*): actores que se hacen pasar por la cámara o por MediaPipe.

| Archivo | Qué vigila |
|---|---|
| `test_data_extraction.py` | Los videos se reparten bien y nadie usa espejo |
| `test_issue5.py` | `config.json`, las señas elegidas y el enlace al sitio web |
| `test_issue17.py` | Los submenús no se caen con rutas malas |
| `test_issue19.py` | Los cuadros sin detección no dejan huecos |
| `test_issue20.py` | El submenú de entrenamiento |
| `test_issue21.py` | El modelo y sus etiquetas van juntos |
| `test_issue24.py` | Ningún video o persona está en dos montones |
| `test_issue71.py` | Seguridad del workspace, privacidad del registro y CI |
| `test_realtime_window.py` | La ventana abre y cierra aunque no haya nadie |
| `test_repo_hygiene.py` | No hay videos ni modelos en git, ni imports de TensorFlow |

```bash
uv run python -m unittest discover -s tests
```

---

## 16. Límites conocidos

Un buen technical review también cuenta lo que no es perfecto. Esto es lo que muestra el código hoy.

**Pueden afectar los datos o las predicciones**

1. **`BUENO1.mp4` se confunde con `NO`** en la opción 3 → 1. El código busca el nombre de la seña dentro del nombre del archivo, y "BUE**NO**" contiene "NO", que está antes en la lista. Los datos se guardarían en la carpeta de `NO` y reemplazarían los que había. La opción 3 → 2 no tiene este problema, porque usa el nombre de la carpeta.
2. **La opción 3 → 1 reemplaza toda la seña.** Llena todas las secuencias de la seña con ese único video.
3. **El ritmo no es igual en los videos y en la cámara.** La extracción reparte 30 cuadros en todo el video. La cámara usa los últimos 30 cuadros seguidos. Si el video dura mucho más que esos 30 cuadros, el movimiento se ve a otra velocidad.
4. **Los cuadros sin detección se tratan distinto.** En la extracción se guardan como ceros. En vivo se saltan.
5. **La cara no se normaliza**, así que la posición de la persona en la imagen todavía influye.
6. **La memoria de MediaPipe pasa de un video a otro**, porque la extracción usa el mismo objeto para todas las secuencias de una seña.

**Afectan la comodidad**

7. **La pausa de un segundo por secuencia** suma unos 20 minutos con 12 señas y 100 secuencias.
8. **Las barras de las últimas señas pueden quedar fuera de la imagen.** Cada una ocupa 40 píxeles, y 12 no caben en una cámara de 480 píxeles de alto.
9. **No se puede repetir una seña seguida** en la frase en vivo.

**Código que hoy no se usa:** `random_augmentation`, `cmd_video_editing_placeholder` y `get_video_by_name`.

---

## Las cinco reglas para recordar

1. **El entrenamiento y la cámara deben ver lo mismo.**
2. **El modelo y su `.labels.json` siempre viajan juntos.**
3. **Todo vive en el workspace.**
4. **Los videos de señas son datos personales.** No salen de tu computadora ni van a git.
5. **Si cambian los puntos clave**, hay que extraer (opción 3), entrenar y guardar de nuevo (opción 6). Si solo cambia el modelo, basta con entrenar y guardar.
