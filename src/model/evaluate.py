import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.utils.config import BATCH_SIZE, IMAGE_SIZE, MODEL_PATH, TEST_DIR, PROJECT_ROOT


def _infer_model_type(model_path: Path) -> str:
    return "efficientnet" if "efficientnet" in model_path.name.lower() else "baseline"


def _make_test_data(model_type: str):
    if model_type == "efficientnet":
        from tensorflow.keras.applications.efficientnet import preprocess_input
        datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    else:
        datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    return datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False,
    )


def evaluate_and_save(model_path: Path, model_type: str, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading model: {model_path}")
    model = load_model(model_path)
    test_data = _make_test_data(model_type)

    print("Running inference on test dataset...")
    start = time.perf_counter()
    probs = model.predict(test_data, verbose=1).ravel()
    elapsed = time.perf_counter() - start

    preds = (probs >= 0.5).astype(int)
    y_true = test_data.classes
    class_names = list(test_data.class_indices.keys())

    # Calculate metrics
    acc = float(accuracy_score(y_true, preds))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, preds, average="binary")
    latency_ms_per_image = (elapsed / max(1, len(y_true))) * 1000.0
    
    cm = confusion_matrix(y_true, preds)
    clf_report = classification_report(y_true, preds, target_names=class_names)

    metrics_dict = {
        "timestamp": datetime.now().isoformat(),
        "model_file": model_path.name,
        "model_type": model_type,
        "test_samples": len(y_true),
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "latency_ms_per_image": latency_ms_per_image,
        "confusion_matrix": cm.tolist()
    }

    # 1. Save JSON
    json_path = output_dir / "metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics_dict, f, indent=4)
        
    # 2. Save Markdown Report
    md_path = output_dir / "evaluation_report.md"
    with open(md_path, "w") as f:
        f.write(f"# Model Evaluation Report\n\n")
        f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**Model:** `{model_path.name}`\n")
        f.write(f"**Type:** `{model_type}`\n\n")
        f.write(f"## Core Metrics\n")
        f.write(f"- **Accuracy:** {acc:.4f} ({(acc*100):.2f}%)\n")
        f.write(f"- **Precision:** {precision:.4f}\n")
        f.write(f"- **Recall:** {recall:.4f}\n")
        f.write(f"- **F1 Score:** {f1:.4f}\n")
        f.write(f"- **Avg Latency:** {latency_ms_per_image:.2f} ms / image\n\n")
        f.write(f"## Classification Report\n```text\n{clf_report}\n```\n\n")
        f.write(f"## Confusion Matrix\n```text\n")
        f.write(f"                 Predicted {class_names[0]} | Predicted {class_names[1]}\n")
        f.write(f"Actual {class_names[0]}  | {cm[0][0]:<14} | {cm[0][1]:<14}\n")
        f.write(f"Actual {class_names[1]}  | {cm[1][0]:<14} | {cm[1][1]:<14}\n")
        f.write(f"```\n")

    print("\nEvaluation Complete!")
    print(f"Results saved to: {output_dir}")
    print(f"- {json_path.name}")
    print(f"- {md_path.name}")

    return md_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detailed Model Evaluation & Saving Artifacts")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to model")
    parser.add_argument(
        "--output-dir", 
        type=Path, 
        default=PROJECT_ROOT / "logs" / "evaluation_results",
        help="Directory to save evaluation artifacts"
    )
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    model_type = _infer_model_type(args.model)
    evaluate_and_save(args.model, model_type, args.output_dir)
