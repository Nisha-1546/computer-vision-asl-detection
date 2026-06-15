"""Headless prediction loop for debugging (no Tk, no browser).

Opens the local webcam, runs MediaPipe HandLandmarker, renders the skeleton,
runs the CNN, and overlays the predicted letter.
"""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.disambiguation import resolve_letter  # noqa: E402
from ml.skeleton import render_skeleton  # noqa: E402

BBOX_OFFSET = 29
INFER_SIZE = 224

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_LANDMARKER_PATH = Path(__file__).resolve().parent / "weights" / "hand_landmarker.task"


def _ensure_hand_landmarker_model() -> Path:
    if not HAND_LANDMARKER_PATH.exists():
        HAND_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe HandLandmarker → {HAND_LANDMARKER_PATH}")
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, HAND_LANDMARKER_PATH)
    return HAND_LANDMARKER_PATH


def main() -> None:
    from tensorflow.keras.models import load_model

    model = load_model(str(Path(__file__).resolve().parent / "weights" / "asl_model.keras"))

    cap = cv2.VideoCapture(0)
    hands = HandLandmarker.create_from_options(
        HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(_ensure_hand_landmarker_model())),
            running_mode=RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
    )
    t0 = time.monotonic()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.monotonic() - t0) * 1000)
        result = hands.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            lms = result.hand_landmarks[0]
            pts_global = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
            xs = [p[0] for p in pts_global]
            ys = [p[1] for p in pts_global]
            x0 = max(0, min(xs) - BBOX_OFFSET)
            y0 = max(0, min(ys) - BBOX_OFFSET)
            x1 = min(w, max(xs) + BBOX_OFFSET)
            y1 = min(h, max(ys) + BBOX_OFFSET)
            bw, bh = x1 - x0, y1 - y0
            pts = [[p[0] - x0, p[1] - y0] for p in pts_global]

            canvas = render_skeleton(pts, bw, bh)
            resized = cv2.resize(canvas, (INFER_SIZE, INFER_SIZE), interpolation=cv2.INTER_AREA)
            resized = resized.astype("float32") / 255.0
            probs = np.asarray(model.predict(resized.reshape(1, INFER_SIZE, INFER_SIZE, 3), verbose=0)[0])
            ranked = np.argsort(probs)[::-1]
            ch1, ch2 = int(ranked[0]), int(ranked[1])
            letter = resolve_letter(pts, ch1, ch2)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (76, 194, 255), 2)
            cv2.putText(frame, letter, (x0, max(30, y0 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (76, 194, 255), 2)

        cv2.imshow("ASL (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
