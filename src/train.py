"""Trains the pipeline on the training split."""
import logging
from src.split_data import get_splits
from src.pipeline import build_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def train_model():
    X_train, X_test, y_train, y_test = get_splits()

    pipeline = build_pipeline()
    logger.info("Training on %d samples...", len(X_train))
    pipeline.fit(X_train, y_train)
    logger.info("Training complete.")

    return pipeline, X_test, y_test


if __name__ == "__main__":
    pipeline, X_test, y_test = train_model()
    print("Model trained. Ready for evaluation.")