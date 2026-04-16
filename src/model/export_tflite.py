from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.utils.config import IMAGE_SIZE, MODEL_PATH, TRAIN_DIR


def _representative_dataset(model_type: str, max_samples: int = 200):
    if model_type == "efficientnet":
        from tensorflow.keras.applications.efficientnet import preprocess_input

        datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    else:
        datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    iterator = datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        batch_size=1,
        class_mode="binary",
        shuffle=True,
    )

    for idx in range(max_samples):
        x_batch, _ = next(iterator)
        yield [x_batch.astype(np.float32)]
        if idx + 1 >= max_samples:
            break


def export_tflite_variants(model_path: Path, output_dir: Path, model_type: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(model_path)

    # Dynamic range quantization
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    dynamic_tflite = converter.convert()
    dynamic_path = output_dir / f"{model_path.stem}_dynamic.tflite"
    dynamic_path.write_bytes(dynamic_tflite)

    # Float16 quantization
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    fp16_tflite = converter.convert()
    fp16_path = output_dir / f"{model_path.stem}_fp16.tflite"
    fp16_path.write_bytes(fp16_tflite)

    # Int8 quantization
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: _representative_dataset(model_type)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    int8_tflite = converter.convert()
    int8_path = output_dir / f"{model_path.stem}_int8.tflite"
    int8_path.write_bytes(int8_tflite)

    print(f"Exported dynamic model: {dynamic_path}")
    print(f"Exported fp16 model:    {fp16_path}")
    print(f"Exported int8 model:    {int8_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export tyre model to car-friendly TFLite formats.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to source .h5 model")
    parser.add_argument("--output-dir", type=Path, default=Path("models"), help="Output directory for .tflite files")
    parser.add_argument(
        "--model-type",
        choices=["auto", "baseline", "efficientnet"],
        default="auto",
        help="Preprocessing type for representative dataset",
    )
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")

    if args.model_type == "auto":
        model_type = "efficientnet" if "efficientnet" in args.model.name.lower() else "baseline"
    else:
        model_type = args.model_type

    export_tflite_variants(args.model, args.output_dir, model_type)


if __name__ == "__main__":
    main()
