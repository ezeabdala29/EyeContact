# EyeContactCPP

Real-time gaze correction for webcams, built for Windows laptops without an NVIDIA GPU.
It makes your eyes look into the camera while you read the screen, and it removes lens reflections when you wear glasses.

## Run

```powershell
.\build.bat
.\build\EyeContactCPP.exe
```

`build.bat` finds Visual Studio (Build Tools 2022 or newer), configures CMake with Ninja and builds every target.
The post-build step copies the DLLs, the Haar cascade and `models/face_landmarker.onnx` next to the executables.

### Dependencies

`libs/` is not in the repository. Unpack these into it before building:

| Folder | Package |
|---|---|
| `libs/opencv/` | OpenCV 4.10.0 for Windows (`opencv-4.10.0-windows.exe`, self-extracting; `libs/opencv/build/x64/vc16/...`) |
| `libs/onnxruntime-dml/` | NuGet `Microsoft.ML.OnnxRuntime.DirectML` 1.24.4 (a `.nupkg` is a zip) |
| `libs/directml/` | NuGet `Microsoft.AI.DirectML` 1.15.4 |
| `libs/imgui/` | Dear ImGui 1.93.1 sources |

### Test data

Most unit tests run on synthetic faces. The tests and evaluation that use real footage need files that are not redistributed here (`tests/data/frame*.png`, `tests/data/user_*.png`, `tests/data/real/`, `tests/data/demo_video.avi`, evaluation weights); without them those tests report the missing file.

Two windows open:

| Window | Purpose |
|---|---|
| `Camara Limpia - OBS` | The corrected camera image only, drawn 1:1 with no overlays. Capture it from OBS. |
| `EyeContact - Panel de Control` | All settings, a live preview with optional debug overlays, and timings. |

Press `Ctrl+Alt+E` anywhere to toggle the effect. Settings, including the calibration, are saved to `build\settings.ini`.

## OBS setup

1. Add a source: **Window Capture**, then pick `[EyeContactCPP.exe]: Camara Limpia - OBS`.
2. Set the capture method to **Windows 10 (1903 and up)**.
3. Optional: start **Virtual Camera** in OBS so Zoom, Meet or Teams can use the corrected image.

Close the panel's preview or minimize it if you need CPU headroom. The OBS window keeps updating.

## First use

1. Sit as you normally do and look straight into the camera lens.
2. Click **Calibrar**. It takes about half a second and stores your personal "looking at the camera" position.
3. Keep **Automático** mode. It warps the eye for small deviations, which looks the most natural, and re-renders your own iris centred when you look far left, right, up or down.

## Glasses

The **Gafas y reflejos** section has two stages.
At the "Toda la lente" level they run only when a glasses frame is detected: the thin, dark, continuous lower rim under both eyes.
Without glasses, only reflections inside the eye are processed, so bare skin is never retouched.

- **Glints**: small white reflections from lamps and windows, removed by morphological top-hat detection and inpainting.
- **Coloured reflections**: the cyan or blue glow the screen leaves on anti-reflective coatings. The reflection is modelled as additive light on top of the skin. Its colour is replaced by the local skin colour and the extra brightness is subtracted, so the skin texture survives. The skin colour reference comes from a ring just outside the frame, fitted as a plane, so screen light falling on the face (inside and outside the lens alike) is left alone.

A white reflection that covers the whole lens carries no recoverable information.
Lower the screen brightness or tilt the glasses slightly if that happens.

## How it works

| Stage | Details |
|---|---|
| Landmarks | MediaPipe Face Mesh V2 (478 points, iris included), ONNX Runtime with DirectML or CPU. The `Automático` engine measures both at start-up and keeps the faster one. |
| Tracking | ROI from the previous frame's landmarks; re-acquisition with the YuNet face detector when the face is lost (Haar cascade only if its model is missing: Haar missed faces with thick glasses frames in ~40% of a real session); One Euro filter on x, y and z. |
| Target | Along the eye, the middle between the corners; across it, a fixed height above the corner line (the lids follow the eye up and down, so the lid middle cannot see an upward look). Corrected by 3D head pose, your calibration and the fine offsets. |
| Correction | **Neural** (default, `Red neuronal` in the panel): the warping CNN of *Look at Me!* (Hsu et al. 2019) moves your real eye — iris, lids, lashes and light — by the angle that puts the iris on the target. It runs on the GPU (DirectML, ~4 ms per eye) and, after half a second of tracking, measures with the face mesh itself how far it moves your iris per degree in each direction (the network is not symmetric: for one user it moves the iris twice as far to one side as to the other). It corrects looks at the screen and around the camera; as NVIDIA Broadcast does, looks beyond the range it redirects cleanly (about 18° horizontally and 25° vertically for the network, i.e. looking well away) fade back to your real eyes over a fraction of a second, both eyes together, instead of showing a torn or smeared eye; it is never mixed with another renderer, so there is always a single iris. With `Red neuronal` off, the geometric correction is used: Gaussian warp for small deviations, or sclera reconstruction plus your own iris drawn from a learned template. |
| Safety | Every change is confined to the eyelid polygon, with feathered edges. Blinks fade the effect out using the eye aspect ratio. |

## Neural model

`models/face_landmarker.onnx` is the MediaPipe Face Mesh V2 landmark model from Google's `face_landmarker.task` (Apache-2.0).
`models/face_detection_yunet_2023mar.onnx` is YuNet from OpenCV Zoo (MIT, see `models/LICENSE-yunet.txt`).

In dim light the network's input is brightened and its "add light" term uses the eye's own brightest tone instead of pure white; small deviations (under 0.01 eye widths horizontally, 0.02 vertically) are left alone, because the network answers even a few degrees by moving the lids.

### Real-world check

`EyeContactCLI --record-guided 0 --output tests/data/real/session.avi` opens a window that tells you where to look (camera, left, right, up, down, diagonals, free) in bright, medium and dark light, and writes one video per level. Evaluate each with `python -I tests/eval/evaluate.py --video tests/data/real/session_dark.avi --step 3 --out tests/out/real_dark`. One frame per prompt and level is kept in `tests/data/real/frames/` for the unit tests.

`models/gaze_warp_L.onnx` and `models/gaze_warp_R.onnx` come from <https://github.com/chihfanhsu/gaze_correction> (BSD-3, see `models/LICENSE-gaze_warp.txt`). To rebuild them from the original TensorFlow checkpoints:

```
python convert_gaze_warp.py dump <gaze_correction_system/weights/warping_model/flx/12> <work_dir> <gaze_correction_system>   # Python with tensorflow
python convert_gaze_warp.py export <work_dir> models                                                                       # Python with torch + onnx
```

The export step checks the converted network against the original TensorFlow graph and refuses to write the models if they differ.

## Tests

Run from the project root (the tests read `tests/data`):

```powershell
.\build\EyeContactTests.exe
```

Inside a Visual Studio developer shell, `ctest --test-dir build --output-on-failure` runs the same suite.

The 20 tests cover:

- The One Euro filter.
- Synthetic eyes looking in 9 directions (centre, left, right, up, down and the diagonals), in Auto and Re-render modes. The iris must end within 0.05 eye widths of the camera target.
- Warp mode.
- No pixel outside the eyelids, including the glasses frame, may change.
- Blink and disabled pass-through.
- Head-pose sign and calibration.
- Glint and coloured-reflection removal; a clean lens, screen light on the face and a face without glasses are left untouched; glasses-frame detection.
- Landmark agreement with MediaPipe on a real frame (DirectML and CPU).
- A real averted-gaze frame corrected end to end.

`tests/eval/evaluate.py` scores the demo video with an independent eye-contact CNN (rehg-lab) before and after correction.
It needs Python with `onnxruntime`, `opencv-python`, `mediapipe` and `torch`, plus the test data in `tests/data`.

## CLI

```powershell
.\build\EyeContactCLI.exe --input video.mp4 --output out.avi --device auto --csv stats.csv
```

Options: `--mode auto|warp|rerender`, `--intensity 0..1`, `--deglare off|eyes|lens`, `--no-headpose`, `--no-neural`, `--side-by-side`, `--max-frames N`.

## Fallas encontradas y estado de la corrección

Se analizó el proyecto completo (src/core, src/app, src/tools, tests). Se usaron los 20 tests existentes como línea de base: todos pasan, pero son rostros sintéticos idealizados sin sombra bajo el ojo, por lo que no captan los problemas reportados.

| # | Falla | Dónde está | Estado |
|---|-------|------------|--------|
| 1 | **Mancha intermitente bajo el párpado al mirar hacia un lado.** Al mirar de lado, el anillo de reconstrucción de la esclerota (`rExt = 1.8 × radio del iris`) alcanzaba la piel cálida del párpado inferior / zona bajo el ojo dentro del polí­pado del párpado y la blanqueaba, creando una mancha que parpadea. | `src/core/GazeCorrector.hpp` → `reconstructSclera` (anillo de restos oscuros del iris) | **Corregido y verificado:** anillo reducido a `1.25 × radio del iris`, exclusión de piel cálida (canal rojo claramente por encima del azul) y guardia de "bajo el párpado" (`dy > 0.40 × radio del iris`) en ambos pases de reemplazo. Prueba `gaze_no_blotch_under_lower_lid_side_gaze`. |
| 2 | **La mirada lateral no queda fija en la cámara; se nota al mirar de lado.** En modo Auto la histeresis entre "deformar" y "re-dibujar el iris" (umbrales 0.40/0.55 según el blend actual) hace parpadear el modo, y el warp está limitado por el pliegue libre (`warpLimit`), así que en mirada grande el iris no llega al objetivo. | `src/core/GazeCorrector.hpp` → selección de renderizador (líneas ~163-171) | **Corregido y verificado:** umbral único sin histeresis (`need > 0.30`) más paso bajo temporal; la mirada lateral activa el re-dibujo del iris centrado en la cámara (vista fija, estilo NVIDIA Broadcast) y funciona en DirectML/CPU sin GPU NVIDIA. Prueba `gaze_auto_locks_side_gaze_to_camera`. |
| 3 | **El ojo redibujado se ve falso en video (como una foto/pegatina encima del iris).** La plantilla de iris es estática y no se adapta a la iluminación del frame; el reflejo (catchlight) está en una posición fija; los bordes se ven artificiales. | `src/core/GazeCorrector.hpp` → `renderEye` (color, catchlight, bordes) | **Corregido:** color-matching de la iris renderizada al frame actual (media/desvío por canal), catchlight dinámico (se mueve con la dirección de mirada como un reflejo corneal real) y bordes de limbus suaves. Prueba `gaze_rerender_iris_colour_adapts_to_frame`. |
| 4 | **Falta cobertura de prueba para sombra bajo el ojo, mirada lateral real y realismo de la iris.** Los tests sintéticos usan piel plana y no reproducen los problemas. | `tests/unit_tests.cpp` | **Corregido:** se agregaron las tres pruebas de regresión anteriores. |

## Cómo probar con video real

Graba un video mirándote a la cámara y luego hacia los lados, y pásalo por el CLI para inspeccionar frame a frame:

```powershell
.\build\EyeContactCLI.exe --input tu_video.mp4 --output out.avi --mode auto --device auto --side-by-side
```

- `--mode auto`: queda fijo en la cámara para mirada pequeña y re-dibuja el iris para mirada lateral.
- `--mode rerender`: fuerza re-dibujo del iris siempre (útil para comparar realismo).
- `--side-by-side`: escribe original | corregido lado a lado para comparar.
- Abre `out.avi` y fíjate en que la iris se vea natural (sin mancha bajo el párpado y sin aspecto de pegatina) cuando mirás hacia un lado.

## Pruebas automatizadas

Desde la raíz del proyecto:

```powershell
.\build.bat
build\EyeContactTests.exe
```

Deben pasar todas las pruebas (23 tras las mejoras de realismo), en particular:
- `gaze_no_blotch_under_lower_lid_side_gaze` — sin mancha bajo el párpado.
- `gaze_auto_locks_side_gaze_to_camera` — mirada lateral fija en la cámara.
- `gaze_rerender_iris_colour_adapts_to_frame` — la iris renderizada toma el color del frame actual.
- `gaze_never_touches_pixels_outside_eyelids` — ningún píxel fuera de los párpados/marco de gafas cambia.

> Nota: estos cambios tocan `GazeCorrector`, que es compartido por todos los modos de mirada. Antes de dar por cerrado, ejecutar la suite completa y confirmar `gaze_never_touches_pixels_outside_eyelids` (ningún píxel fuera de los párpados o el marco de gafas cambia).

