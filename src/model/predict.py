from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from tensorflow.keras.models import load_model

from src.data.preprocess import preprocess_image_for_model
from src.utils.config import IMAGE_SIZE, INDEX_TO_CLASS


def load_trained_model(model_path: Path | str, fail_on_missing: bool = False):
    model_path = Path(model_path)
    if not model_path.exists():
        if fail_on_missing:
            raise FileNotFoundError(f"Model file not found: {model_path}")
        return None
    return load_model(model_path)


def crack_score(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return float(np.count_nonzero(edges) / edges.size)


def wear_estimation(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    mid_band = hist[70:180].sum()
    total = hist.sum() if hist.sum() > 0 else 1.0
    return float(mid_band / total)


def predict_image(model: Any, image_bgr: np.ndarray) -> Dict[str, Any]:
    processed = preprocess_image_for_model(image_bgr, IMAGE_SIZE)
    pred = float(model.predict(np.expand_dims(processed, axis=0), verbose=0)[0][0])

    label_idx = 1 if pred >= 0.5 else 0
    status = INDEX_TO_CLASS[label_idx].capitalize()
    confidence = pred if label_idx == 1 else (1.0 - pred)

    return {
        "status": status,
        "confidence": float(confidence),
        "raw_score": pred,
        "crack_score": crack_score(image_bgr),
        "wear_score": wear_estimation(image_bgr),
    }
