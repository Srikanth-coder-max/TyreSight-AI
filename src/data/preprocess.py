import shutil
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from src.data.loader import list_image_files
from src.utils.config import IMAGE_SIZE, RANDOM_STATE, SPLITS_DIR


def apply_lighting_fix(image_bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y)
    return cv2.cvtColor(cv2.merge([y_eq, cr, cb]), cv2.COLOR_YCrCb2BGR)


def reduce_noise(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image_bgr, (3, 3), 0)


def blur_score(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def preprocess_image_for_model(image_bgr: np.ndarray, image_size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    image_bgr = apply_lighting_fix(image_bgr)
    image_bgr = reduce_noise(image_bgr)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = cv2.resize(image_rgb, image_size)
    return image_rgb.astype(np.float32) / 255.0


def _reset_split_dir(split_dir: Path) -> None:
    if split_dir.exists():
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)


def _copy_to_split(samples, split_name: str) -> None:
    split_root = SPLITS_DIR / split_name
    _reset_split_dir(split_root)

    for src_path, label in samples:
        class_name = "good" if label == 0 else "defective"
        dst_dir = split_root / class_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_dir / src_path.name)


def create_data_splits(train_size: float = 0.7, val_size: float = 0.15, test_size: float = 0.15) -> None:
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train_size + val_size + test_size must equal 1.0")

    samples = list_image_files()
    paths, labels = zip(*samples)

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths,
        labels,
        test_size=(1.0 - train_size),
        stratify=labels,
        random_state=RANDOM_STATE,
    )

    val_ratio_of_temp = val_size / (val_size + test_size)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=(1.0 - val_ratio_of_temp),
        stratify=temp_labels,
        random_state=RANDOM_STATE,
    )

    _copy_to_split(list(zip(train_paths, train_labels)), "train")
    _copy_to_split(list(zip(val_paths, val_labels)), "val")
    _copy_to_split(list(zip(test_paths, test_labels)), "test")
