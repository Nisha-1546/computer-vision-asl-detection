"""
Evaluate the trained 8-group ASL CNN on a held-out test set.

Reproduces the exact same deterministic 70/15/15 train/val/test split used by
`train-updated.py` (two sequential `train_test_split` calls with
`random_state=42`, stratified on labels), extracts the test split, runs the
saved `.keras` model on it, prints overall accuracy and a per-group
classification report, and writes a confusion-matrix PNG plus a JSON file with
per-group precision/recall/f1/support.

Run:
    python ml/evaluate.py \
        --data ml/data/ \
        --model ml/weights/asl_model.keras \
        --out ml/weights/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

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

IMG_SIZE = 224
NUM_GROUPS = 8
BATCH = 64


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
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE), method="area")
    img = tf.cast(img, tf.float32) / 255.0
    return img, label


def make_test_dataset(paths, labels):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)
    return ds


def reproduce_test_split(paths, labels):
    # First peel off 30% (val + test combined), keep 70% for train.
    _, p_holdout, _, y_holdout = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=42
    )
    # Then split that 30% in half: 15% val, 15% test.
    _, p_test, _, y_test = train_test_split(
        p_holdout, y_holdout, test_size=0.50, stratify=y_holdout, random_state=42
    )
    return p_test, y_test


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title("Test confusion matrix (8 groups)")
    fig.colorbar(im, ax=ax)
    ticks = np.arange(NUM_GROUPS)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(ticks)
    ax.set_yticklabels(ticks)
    ax.set_xlabel("Predicted group")
    ax.set_ylabel("True group")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(int(cm[i, j])),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("ml/data/"))
    parser.add_argument("--model", type=Path, default=Path("ml/weights/asl_model.keras"))
    parser.add_argument("--out", type=Path, default=Path("ml/weights/"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    print(f"Scanning dataset at {args.data}...")
    paths, labels = collect_paths(args.data)
    if not paths:
        raise SystemExit("No images found. Check dataset folder structure.")
    print(f"Found {len(paths)} images across {NUM_GROUPS} groups.")

    p_test, y_test = reproduce_test_split(paths, labels)
    print(f"Test set size: {len(p_test)}")

    print(f"Loading model from {args.model}...")
    model = tf.keras.models.load_model(str(args.model))

    test_ds = make_test_dataset(p_test, y_test)
    probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = np.asarray(y_test)

    group_labels = list(range(NUM_GROUPS))
    overall_acc = float(accuracy_score(y_true, y_pred))
    print(f"\nOverall accuracy: {overall_acc:.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred, labels=group_labels, digits=3, zero_division=0
    ))

    cm = confusion_matrix(y_true, y_pred, labels=group_labels)
    cm_path = args.out / "confusion_matrix.png"
    plot_confusion_matrix(cm, cm_path)
    print(f"Confusion matrix saved to {cm_path}")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=group_labels, zero_division=0
    )
    per_group = {
        int(g): {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, g in enumerate(group_labels)
    }
    metrics = {
        "overall_accuracy": overall_acc,
        "num_test": int(len(y_true)),
        "per_group": per_group,
    }
    metrics_path = args.out / "per_group_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Per-group metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
