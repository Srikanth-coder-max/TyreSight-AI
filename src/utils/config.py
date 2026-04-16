from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
TRAIN_DIR = SPLITS_DIR / "train"
VAL_DIR = SPLITS_DIR / "val"
TEST_DIR = SPLITS_DIR / "test"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

MODEL_PATH = MODELS_DIR / "tyre_model_efficientnetb0.h5"
PREDICTION_LOG_PATH = LOGS_DIR / "prediction_history.csv"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
RANDOM_STATE = 42

CLASS_TO_INDEX = {"good": 0, "defective": 1}
INDEX_TO_CLASS = {v: k for k, v in CLASS_TO_INDEX.items()}
