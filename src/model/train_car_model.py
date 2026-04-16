"""End-to-end script to train, validate, and export a car-installable tyre health model.

This script:
1. Trains EfficientNetB0 with frozen base (phase 1)
2. Fine-tunes top layers (phase 2)
3. Validates accuracy >= 85% on the test set
4. Exports to TFLite (dynamic, fp16, int8) for edge deployment in cars
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.model.cnn_model import build_efficientnet_model
from src.utils.config import BATCH_SIZE, IMAGE_SIZE, MODELS_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR

ACCURACY_THRESHOLD = 0.85
OUTPUT_MODEL_PATH = MODELS_DIR / "tyre_model_efficientnetb0.h5"


def _make_datagen(directory: Path, shuffle: bool, augment: bool = False):
    if augment:
        datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            rotation_range=25,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.15,
            zoom_range=0.25,
            horizontal_flip=True,
            brightness_range=[0.7, 1.3],
            fill_mode="nearest",
        )
    else:
        datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    return datagen.flow_from_directory(
        directory,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=shuffle,
    )


def _compute_class_weights(train_data) -> dict:
    class_counts = np.bincount(train_data.classes)
    total = sum(class_counts)
    weights = {}
    for idx, count in enumerate(class_counts):
        weights[idx] = total / (len(class_counts) * count)
    print(f"  Class distribution: {dict(enumerate(class_counts))}")
    print(f"  Class weights: {weights}")
    return weights


def _evaluate(model, test_data) -> float:
    probs = model.predict(test_data, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)
    y_true = test_data.classes

    acc = float(accuracy_score(y_true, preds))

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Test Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    print(f"\n  Classification Report:")
    print(classification_report(y_true, preds, target_names=["Good", "Defective"]))
    print(f"  Confusion Matrix:")
    cm = confusion_matrix(y_true, preds)
    print(f"    {cm}")
    print("=" * 60)
    return acc


def main():
    print("=" * 60)
    print("CAR-INSTALLABLE TYRE HEALTH MODEL TRAINING")
    print("=" * 60)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Data ────────────────────────────────────────────────────
    print("\n[1/5] Loading data...")
    train_data = _make_datagen(TRAIN_DIR, shuffle=True, augment=True)
    val_data = _make_datagen(VAL_DIR, shuffle=False, augment=False)
    test_data = _make_datagen(TEST_DIR, shuffle=False, augment=False)
    class_weights = _compute_class_weights(train_data)

    # ── Phase 1: Frozen base training ───────────────────────────
    print("\n[2/5] Phase 1 — Training with frozen EfficientNetB0 base...")
    model = build_efficientnet_model(fine_tune=False)

    callbacks_p1 = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        ModelCheckpoint(str(OUTPUT_MODEL_PATH), monitor="val_loss", save_best_only=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
    ]

    start = time.perf_counter()
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=25,
        callbacks=callbacks_p1,
        class_weight=class_weights,
    )
    p1_time = time.perf_counter() - start
    print(f"  Phase 1 completed in {p1_time:.1f}s")

    p1_acc = _evaluate(model, test_data)

    # ── Phase 2: Fine-tune top layers ───────────────────────────
    print("\n[3/5] Phase 2 — Fine-tuning top layers...")

    # Find and unfreeze top 20 layers of the EfficientNetB0 base model
    base_model = None
    for layer in model.layers:
        if hasattr(layer, 'layers') and len(layer.layers) > 10:  # EfficientNetB0 has many sublayers
            base_model = layer
            break

    if base_model is None:
        print("  WARNING: Could not find base model layer, skipping fine-tuning")
    else:
        base_model.trainable = True
        for layer in base_model.layers[:-20]:
            layer.trainable = False

    trainable_count = sum(1 for l in model.trainable_weights)
    print(f"  Unfrozen {trainable_count} layers for fine-tuning")

    # Recompile with lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_p2 = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        ModelCheckpoint(str(OUTPUT_MODEL_PATH), monitor="val_loss", save_best_only=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-8, verbose=1),
    ]

    start = time.perf_counter()
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=15,
        callbacks=callbacks_p2,
        class_weight=class_weights,
    )
    p2_time = time.perf_counter() - start
    print(f"  Phase 2 completed in {p2_time:.1f}s")

    # ── Final evaluation ────────────────────────────────────────
    print("\n[4/5] Final evaluation on test set...")
    final_acc = _evaluate(model, test_data)

    # Save final model
    model.save(str(OUTPUT_MODEL_PATH))
    print(f"\n  Model saved to {OUTPUT_MODEL_PATH}")
    print(f"  Total training time: {p1_time + p2_time:.1f}s")

    # ── Accuracy gate ───────────────────────────────────────────
    if final_acc < ACCURACY_THRESHOLD:
        print(f"\n  ⚠ WARNING: Accuracy {final_acc:.4f} is below {ACCURACY_THRESHOLD:.2f} threshold")
        print(f"  The model may need more data or training iterations.")
    else:
        print(f"\n  ✓ PASS: Accuracy {final_acc:.4f} meets {ACCURACY_THRESHOLD:.2f} threshold!")

    # ── TFLite export ───────────────────────────────────────────
    print("\n[5/5] Exporting TFLite models for car deployment...")
    from src.model.export_tflite import export_tflite_variants

    export_tflite_variants(OUTPUT_MODEL_PATH, MODELS_DIR, model_type="efficientnet")

    # ── Summary ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE — SUMMARY")
    print("=" * 60)
    print(f"  Phase 1 accuracy (frozen):     {p1_acc:.4f}")
    print(f"  Phase 2 accuracy (fine-tuned):  {final_acc:.4f}")
    print(f"  Accuracy threshold:            {ACCURACY_THRESHOLD}")
    print(f"  Gate status:                   {'PASS ✓' if final_acc >= ACCURACY_THRESHOLD else 'FAIL ✗'}")
    print(f"\n  Generated files:")
    print(f"    Keras: {OUTPUT_MODEL_PATH}")
    for suffix in ["_dynamic.tflite", "_fp16.tflite", "_int8.tflite"]:
        tflite_path = MODELS_DIR / f"{OUTPUT_MODEL_PATH.stem}{suffix}"
        if tflite_path.exists():
            size_mb = tflite_path.stat().st_size / (1024 * 1024)
            print(f"    TFLite: {tflite_path.name} ({size_mb:.1f} MB)")
    print(f"\n  For car deployment:")
    print(f"    - Use fp16 for GPU/NPU edge hardware")
    print(f"    - Use int8 for CPU-only embedded (best latency/power)")
    print("=" * 60)

    if final_acc < ACCURACY_THRESHOLD:
        sys.exit(1)


if __name__ == "__main__":
    main()
