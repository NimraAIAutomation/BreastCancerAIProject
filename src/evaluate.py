"""Evaluates the trained pipeline with metrics suited to imbalanced medical classification."""
import logging
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    recall_score,
    roc_auc_score,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

REPORTS_DIR = Path("reports")


def evaluate_model(pipeline, X_test, y_test) -> dict:
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, target_names=["malignant", "benign"])
    recall_malignant = recall_score(y_test, y_pred, pos_label=0)
    roc_auc = roc_auc_score(y_test, y_proba)

    logger.info("Classification Report:\n%s", report)
    logger.info("Recall (malignant) — PRIMARY METRIC: %.4f", recall_malignant)
    logger.info("ROC-AUC: %.4f", roc_auc)

    REPORTS_DIR.mkdir(exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["malignant", "benign"]).plot(cmap="Blues")
    plt.title("Confusion Matrix - Test Set")
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    return {"recall_malignant": recall_malignant, "roc_auc": roc_auc}

if __name__ == "__main__":
    from src.train import train_model
    pipeline, X_test, y_test = train_model()
    metrics = evaluate_model(pipeline, X_test, y_test)
    print(metrics)