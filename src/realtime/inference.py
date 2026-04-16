import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import cv2

from src.data.preprocess import blur_score
from src.model.predict import predict_image
from src.utils.config import LOGS_DIR, PREDICTION_LOG_PATH


def _ensure_log_file(log_file: Path = PREDICTION_LOG_PATH) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if not log_file.exists():
        with log_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "timestamp",
                    "camera_id",
                    "status",
                    "confidence",
                    "blur_score",
                    "crack_score",
                    "wear_score",
                ]
            )


def log_prediction(camera_id: int, result: Dict[str, Any], current_blur: float) -> None:
    _ensure_log_file()
    with PREDICTION_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                datetime.utcnow().isoformat(),
                camera_id,
                result["status"],
                round(result["confidence"], 6),
                round(current_blur, 3),
                round(result["crack_score"], 6),
                round(result["wear_score"], 6),
            ]
        )


def annotate_frame(frame, result: Dict[str, Any], current_blur: float):
    color = (0, 180, 0) if result["status"].lower() == "good" else (0, 0, 220)
    cv2.putText(
        frame,
        f"{result['status']} ({result['confidence']:.2f})",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
    )
    cv2.putText(
        frame,
        f"Blur:{current_blur:.1f} Crack:{result['crack_score']:.3f} Wear:{result['wear_score']:.3f}",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    if current_blur < 80.0:
        cv2.putText(
            frame,
            "Low focus warning",
            (12, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 215, 255),
            2,
        )
    return frame


def run_inference_on_frame(model, frame, camera_id: int):
    current_blur = blur_score(frame)
    result = predict_image(model, frame)
    log_prediction(camera_id, result, current_blur)
    return annotate_frame(frame, result, current_blur), result
