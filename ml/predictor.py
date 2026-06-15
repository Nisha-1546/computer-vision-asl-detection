"""Lazy-loaded model wrapper. Keeps TensorFlow import out of import-time."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ml.disambiguation import resolve_letter
from ml.skeleton import render_skeleton

INFER_SIZE = 224
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "weights" / "asl_model.keras"

_model = None
_model_lock = threading.Lock()


def _load_model():
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is None:
            from tensorflow.keras.models import load_model

            path = os.environ.get("ASL_MODEL_PATH", str(DEFAULT_MODEL_PATH))
            _model = load_model(path)
    return _model


def predict_letter(pts: Sequence[Sequence[int]], bbox_w: int, bbox_h: int) -> dict:
    """Render skeleton, run CNN, apply disambiguation, return prediction."""
    canvas = render_skeleton(pts, bbox_w, bbox_h)
    resized = cv2.resize(canvas, (INFER_SIZE, INFER_SIZE), interpolation=cv2.INTER_AREA)
    resized = resized.astype("float32") / 255.0
    model = _load_model()
    probs = np.asarray(model.predict(resized.reshape(1, INFER_SIZE, INFER_SIZE, 3), verbose=0)[0], dtype="float32")

    ranked = np.argsort(probs)[::-1]
    ch1, ch2 = int(ranked[0]), int(ranked[1])
    confidence = float(probs[ch1])

    letter = resolve_letter(pts, ch1, ch2)
    return {"letter": letter, "confidence": confidence, "group": ch1}
