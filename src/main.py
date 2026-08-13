#End-to-end pipeline runner: train, evaluate, save.
import logging

from src.train import train_model
from src.evaluate import evaluate_model
from src.save_model import save_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main():
    pipeline, X_test, y_test = train_model()
    metrics = evaluate_model(pipeline, X_test, y_test)
    save_pipeline(pipeline)

    if metrics["recall_malignant"] < 0.90:
        logger.warning("Malignant recall below 0.90 — unacceptable for diagnostic use.")
    else:
        logger.info("Model meets recall threshold. Ready for deployment review.")


if __name__ == "__main__":
    main()