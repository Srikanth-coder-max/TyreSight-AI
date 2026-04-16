from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.utils.config import BATCH_SIZE, IMAGE_SIZE, MODEL_PATH, TEST_DIR


def _infer_model_type(model_path: Path) -> str:
    return "efficientnet" if "efficientnet" in model_path.name.lower() else "baseline"


def _preprocess_fn(model_type: str) -> Callable | None:
    if model_type == "efficientnet":
        from tensorflow.keras.applications.efficientnet import preprocess_input

        return preprocess_input
    return None


def _make_test_data(model_type: str):
    preprocess = _preprocess_fn(model_type)
    if preprocess is not None:
        datagen = ImageDataGenerator(preprocessing_function=preprocess)
    else:
        datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    return datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False,
    )


def evaluate_h5(model_path: Path, model_type: str) -> Tuple[float, float, float, float, float]:
    model = load_model(model_path)
    test_data = _make_test_data(model_type)

    start = time.perf_counter()
    probs = model.predict(test_data, verbose=0).ravel()
    elapsed = time.perf_counter() - start

    preds = (probs >= 0.5).astype(int)
    y_true = test_data.classes

    acc = float(accuracy_score(y_true, preds))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, preds, average="binary")
    latency_ms_per_image = (elapsed / max(1, len(y_true))) * 1000.0

    return acc, float(precision), float(recall), float(f1), latency_ms_per_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Developer-side performance gate for tyre classifier.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to .h5 model")
    parser.add_argument("--threshold", type=float, default=0.85, help="Minimum required accuracy")
    parser.add_argument(
        "--model-type",
        choices=["auto", "baseline", "efficientnet"],
        default="auto",
        help="Model preprocessing type",
    )
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")

    model_type = _infer_model_type(args.model) if args.model_type == "auto" else args.model_type
    acc, precision, recall, f1, latency_ms = evaluate_h5(args.model, model_type)

    print("Performance Report")
    print(f"Model: {args.model}")
    print(f"Model type: {model_type}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"Avg latency per image: {latency_ms:.2f} ms")

    if acc < args.threshold:
        print(f"FAIL: Accuracy {acc:.4f} is below required threshold {args.threshold:.2f}")
        sys.exit(1)

    print(f"PASS: Accuracy {acc:.4f} meets threshold {args.threshold:.2f}")


if __name__ == "__main__":
    main()
