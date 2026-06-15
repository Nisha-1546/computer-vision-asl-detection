"""
Train the 8-group CNN on the skeleton-image dataset (IMPROVED VERSION)

Dataset layout expected:
    data/A/*.jpg, data/B/*.jpg, ..., data/Z/*.jpg

Fixes:
- Replaced Flatten with GlobalAveragePooling2D (major stability + speed improvement)
- Reduced overfitting risk
- Better GPU efficiency for Colab (Tesla T4)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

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
IMG_SIZE = 400


# ---------------------------
# Dataset utilities
# ---------------------------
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


def _decode(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = tf.cast(img, tf.float32) / 255.0
    return img, label


def make_dataset(paths, labels, batch_size, training: bool):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        ds = ds.shuffle(len(paths), reshuffle_each_iteration=True)

    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# ---------------------------
# Model (FIXED VERSION)
# ---------------------------
def build_model():
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Dropout(0.2),

        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),

        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Dropout(0.3),

        layers.Conv2D(256, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Dropout(0.35),

        # ✅ KEY FIX (replaces Flatten)
        layers.GlobalAveragePooling2D(),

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


# ---------------------------
# Training
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("weights/asl_model.keras"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    # GPU check
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__} — GPUs visible: {gpus or 'none (CPU)'}")

    print(f"Scanning dataset at {args.data}...")
    paths, labels = collect_paths(args.data)

    if not paths:
        raise SystemExit("No images found. Check dataset folder structure.")

    print(f"Found {len(paths)} images across {NUM_GROUPS} groups.")

    # Split dataset
    p_train, p_val, y_train, y_val = train_test_split(
        paths,
        labels,
        test_size=0.15,
        stratify=labels,
        random_state=42
    )

    train_ds = make_dataset(p_train, y_train, args.batch, training=True)
    val_ds = make_dataset(p_val, y_val, args.batch, training=False)

    # Model
    model = build_model()
    model.summary()

    # Callbacks
    args.out.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            filepath=str(args.out),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True
        ),
    ]

    # Train
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    print(f"Best model saved to: {args.out}")


if __name__ == "__main__":
    main()
