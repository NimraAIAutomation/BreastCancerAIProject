#Persists the trained pipeline to disk with joblib.

import logging
from pathlib import Path
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "breast_cancer_pipeline.joblib"


def save_pipeline(pipeline) -> Path:
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    logger.info("Model saved to %s", MODEL_PATH)
    return MODEL_PATH


def load_pipeline():
    return joblib.load(MODEL_PATH)


if __name__ == "__main__":
    from src.train import train_model
    pipeline, X_test, y_test = train_model()
    save_pipeline(pipeline)

    # sanity check: reload and predict
    reloaded = load_pipeline()
    print("Reload check: prediction on first test sample:", reloaded.predict(X_test.iloc[[0]]))