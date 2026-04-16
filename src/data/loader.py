from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.utils.config import CLASS_TO_INDEX, IMAGE_SIZE, RAW_DIR


def discover_class_dirs(raw_dir: Path = RAW_DIR) -> Dict[str, Path]:
    class_dirs: Dict[str, Path] = {}
    for class_name in CLASS_TO_INDEX:
        candidate = raw_dir / class_name
        if candidate.exists() and candidate.is_dir():
            class_dirs[class_name] = candidate
    if len(class_dirs) != len(CLASS_TO_INDEX):
        missing = sorted(set(CLASS_TO_INDEX) - set(class_dirs))
        raise FileNotFoundError(f"Missing class folders in raw data: {missing}")
    return class_dirs


def list_image_files(raw_dir: Path = RAW_DIR) -> List[Tuple[Path, int]]:
    class_dirs = discover_class_dirs(raw_dir)
    samples: List[Tuple[Path, int]] = []
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for class_name, class_path in class_dirs.items():
        label = CLASS_TO_INDEX[class_name]
        for img_path in class_path.rglob("*"):
            if img_path.suffix.lower() in valid_ext:
                samples.append((img_path, label))

    if not samples:
        raise ValueError("No image files found in raw dataset")

    return samples


def read_image(path: Path, image_size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, image_size)
    return image
