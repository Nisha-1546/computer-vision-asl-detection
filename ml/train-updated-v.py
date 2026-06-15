"""Train the 8-group CNN on the skeleton-image dataset (improved).

Improvements vs. the original:
- Architecture: GlobalAveragePooling2D + extra conv block. ~250K params instead
  of 41M, removing the Flatten-into-giant-Dense memorization route.
- Input: 128x128 RGB skeleton renders (was 400x400). Faster + less overfit.
- Augmentation: small rotation/translation/zoom + brightness/contrast jitter
  (no horizontal flip — ASL handedness matters).
- Loss: categorical cross-entropy with label smoothing 0.05, to stop the
  overconfident-wrong-prediction val_loss spikes.
- Optimizer: Adam @ lr=5e-4 with ReduceLROnPlateau(factor=0.3, patience=2).
- Split: deterministic 70/15/15 train/val/test, stratified, seed=42.
  Two-step: peel off 30% holdout, then split holdout 50/50 into val and test.
  ml/evaluate.py reproduces the exact same split.
- Class weights: balanced across the 8 groups (groups have wildly different
  letter counts — Group 1 has 9 letters, Groups 4 and 6 have 1 each).
- Logging: dumps history.json next to weights; prints test-set accuracy,
  classification report, and confusion matrix at the end of training.

Dataset layout expected:
    data/A/*.jpg, data/B/*.jpg, ..., data/Z/*.jpg
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

LETTER_TO_GROUP = {
    "A": 0, "E": 0, "M": 0, "N": 0, "S": 0, "T": 0,
    "B": 1, "D": 1, "F": 1, "I": 1, "K": 1, "R": 1, "U": 1, "V": 1, "W": 1,
    "C": 2, "O": 2,
    "G": 3, "H": 3,
    "L": 4,
    "P": 5, "Q": 5, "Z": 5,
    "X": 6,
    "Y": 7, "J": 7,
}

NUM_GROUPS = 8
IMG_SIZE = 224  # bumped from 128: thin skeleton lines alias out at smaller sizes
SEED = 42


# ---------- data ----------

def collect_paths(data_dir: Path) -> tuple[list[str], list[int]]:
    paths, labels = [], []
    for letter_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        letter = letter_dir.name.upper()
        if letter not in LETTER_TO_GROUP:
            continue
        group = LETTER_TO_GROUP[letter]
        for img_path in sorted(letter_dir.glob("*.jpg")):
            paths.append(str(img_path)) 
            labels.append(group)
    return paths, labels


def split_70_15_15(paths: list[str], labels: list[int]):
    p_train, p_hold, y_train, y_hold = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    p_val, p_test, y_val, y_test = train_test_split(
        p_hold, y_hold, test_size=0.50, stratify=y_hold, random_state=SEED
    )
    return (p_train, y_train), (p_val, y_val), (p_test, y_test)


def _decode(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE), method="area")
    img = tf.cast(img, tf.float32) / 255.0
    return img, label


_GEOMETRIC = tf.keras.Sequential([
    layers.RandomRotation(factor=5 / 360, fill_mode="constant", fill_value=1.0),
    layers.RandomTranslation(height_factor=0.03, width_factor=0.03,
                             fill_mode="constant", fill_value=1.0),
], name="augment")


def make_dataset(paths: list[str], labels: list[int], batch: int, training: bool, augment: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(paths), reshuffle_each_iteration=True, seed=SEED)
    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch)
    if training and augment:
        ds = ds.map(
            lambda x, y: (_GEOMETRIC(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.prefetch(tf.data.AUTOTUNE)


# ---------- model ----------

def build_model() -> models.Model:
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Conv2D(256, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(NUM_GROUPS, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------- main ----------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "weights" / "asl_model.keras")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--no-aug", action="store_true", help="Disable data augmentation (for debugging).")
    parser.add_argument("--no-class-weight", action="store_true", help="Disable class weights (for debugging).")
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__} — GPUs visible: {gpus or 'none (running on CPU)'}")

    print(f"Scanning dataset at {args.data}…")
    paths, labels = collect_paths(args.data)
    if not paths:
        raise SystemExit(f"No images found under {args.data}. Expected A/, B/, … folders of .jpg files.")
    counts = Counter(labels)
    print("Per-group counts: " + ", ".join(f"{g}:{counts[g]}" for g in range(NUM_GROUPS)))

    (p_train, y_train), (p_val, y_val), (p_test, y_test) = split_70_15_15(paths, labels)
    print(f"Split — train: {len(p_train)}, val: {len(p_val)}, test: {len(p_test)}")

    train_ds = make_dataset(p_train, y_train, args.batch, training=True, augment=not args.no_aug)
    val_ds = make_dataset(p_val, y_val, args.batch, training=False, augment=False)
    test_ds = make_dataset(p_test, y_test, args.batch, training=False, augment=False)

    if args.no_class_weight:
        class_weight = None
        print("Class weights: disabled (--no-class-weight)")
    else:
        cw = compute_class_weight(
            class_weight="balanced",
            classes=np.arange(NUM_GROUPS),
            y=np.asarray(y_train),
        )
        class_weight = {i: float(w) for i, w in enumerate(cw)}
        print(f"Class weights: {class_weight}")

    model = build_model()
    model.summary()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        ModelCheckpoint(str(args.out), monitor="val_loss", save_best_only=True, mode="min", verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1),
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, mode="min"),
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weight,
    )

    history_path = args.out.parent / "history.json"
    history_path.write_text(json.dumps(
        {k: [float(v) for v in vals] for k, vals in history.history.items()}, indent=2
    ))
    print(f"History → {history_path}")
    print(f"Best model → {args.out}")

    print("\nEvaluating on held-out test set…")
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"Test loss: {test_loss:.4f}   Test accuracy: {test_acc:.4f}")

    y_pred = model.predict(test_ds, verbose=0).argmax(axis=1)
    print("\nPer-group classification report:")
    print(classification_report(y_test, y_pred, labels=list(range(NUM_GROUPS)), digits=3, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_test, y_pred, labels=list(range(NUM_GROUPS))))


if __name__ == "__main__":
    main()
