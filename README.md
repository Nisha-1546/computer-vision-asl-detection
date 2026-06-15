# ASL Sign Language Detector

Real-time ASL alphabet recognition desktop app built with Tkinter, OpenCV, MediaPipe, and TensorFlow.

The system detects one hand from webcam frames, renders a normalized skeleton image, predicts an ASL letter using an 8-group CNN, and applies landmark-based rules to resolve the final A-Z character.

## Features

- Live webcam inference with MediaPipe Hand Landmarker
- Tkinter desktop UI with:
- Live camera feed
- Skeleton preview panel
- Current character output
- Sentence builder
- Optional word suggestions (`pyenchant`)
- Optional text-to-speech (`pyttsx3`)
- Gesture actions:
- `next` gesture to insert a word boundary
- `Backspace` gesture to delete last character
- Training and evaluation scripts for the CNN pipeline

## Project Structure

```text
E:\Computer vision-Project
|- app.py                     # Main desktop application
|- requirements.txt
|- README.md
`- ml/
   |- predictor.py            # Model loading + inference wrapper
   |- skeleton.py             # Landmark-to-skeleton renderer
   |- disambiguation.py       # Group-to-letter geometric resolver
   |- predict_cli.py          # Headless OpenCV preview
   |- train.py                # Baseline trainer
   |- train-updated-v.py      # Improved trainer (recommended)
   |- evaluate.py             # Held-out test evaluation
   |- data/                   # Training dataset (A..Z folders)
   `- weights/
      |- asl_model.keras      # Trained CNN weights
      `- hand_landmarker.task # MediaPipe task model (auto-downloaded)
```

## How It Works

1. Webcam frame is captured and mirrored.
2. MediaPipe detects 21 hand landmarks.
3. Landmarks are transformed into a normalized skeleton image.
4. CNN predicts one of 8 visual groups.
5. Rule-based disambiguation maps group + landmark geometry to a final letter A-Z.
6. App updates character/sentence and optional suggestions.

## Requirements

- Python 3.10+ (3.13 works in this project)
- Webcam
- OS with GUI support (Windows recommended for current setup)

Install dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` includes core packages plus optional ones:

- Optional `pyttsx3`: enables Speak button
- Optional `pyenchant`: enables suggestion buttons

If optional dependencies are missing, the app still runs and related UI features are disabled gracefully.

## Run the Desktop App

```bash
python app.py
```

On first run, if `ml/weights/hand_landmarker.task` does not exist, it is downloaded automatically.

## Run Headless Debug Preview

```bash
python ml/predict_cli.py
```

This opens a simple OpenCV window and overlays predicted letters. Press `q` to quit.

## Sentence Modes

The app supports two sentence assembly modes via environment variable:

- `stable` (default): auto-commits a letter after stable detection for several frames
- `legacy`: commit behavior using the older next/backspace flow

Set mode before running:

```bash
# Windows PowerShell
$env:ASL_SENTENCE_MODE='legacy'; python app.py

# Bash
ASL_SENTENCE_MODE=legacy python app.py
```

## Model Path Override

Use a custom `.keras` model file:

```bash
# Windows PowerShell
$env:ASL_MODEL_PATH='E:\path\to\model.keras'; python app.py

# Bash
ASL_MODEL_PATH=/path/to/model.keras python app.py
```

## Training

### Recommended (improved) training script

```bash
python ml/train-updated-v.py --data ml/data --out ml/weights/asl_model.keras --epochs 40 --batch 32
```

Useful flags:

- `--no-aug` disable augmentation
- `--no-class-weight` disable class weighting

This script uses:

- Deterministic stratified split (70/15/15)
- Augmentation suitable for hand skeletons
- Class weighting
- Early stopping + LR scheduling
- History export to `ml/weights/history.json`

### Baseline training script

```bash
python ml/train.py --data ml/data --out ml/weights/asl_model.keras --epochs 25 --batch 32
```

## Evaluation

```bash
python ml/evaluate.py --data ml/data --model ml/weights/asl_model.keras --out ml/weights
```

Outputs:

- `ml/weights/confusion_matrix.png`
- `ml/weights/per_group_metrics.json`
- Console classification report and overall accuracy

## Dataset Format

Expected directory layout:

```text
ml/data/
|- A/
|- B/
|- ...
`- Z/
```

Each class folder should contain `.jpg` skeleton images.

## Troubleshooting

- Camera not opening:
- Close other apps using the camera.
- Try changing camera index in `cv2.VideoCapture(0)` inside `app.py`.

- MediaPipe model download fails:
- Ensure internet access for first run.
- Manually place `hand_landmarker.task` at `ml/weights/hand_landmarker.task`.

- Slow inference:
- Reduce camera resolution in `app.py` (`VIDEO_W`, `VIDEO_H`).
- Run on a machine with stronger CPU/GPU.

- TensorFlow install issues:
- Use a clean virtual environment.
- Match Python and TensorFlow versions supported by your platform.

## Notes

- The classifier predicts 8 grouped hand-shape classes, then resolves to letters using geometric rules.
- Performance depends strongly on lighting, camera angle, and how close gesture style matches training data.
