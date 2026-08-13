# Breast Cancer Diagnostic Classifier

A production-style ML pipeline that classifies breast tumor biopsies as **malignant** or **benign** using the UCI Breast Cancer Wisconsin (Diagnostic) dataset, built as a diagnostic-assist proof of concept.

## Problem

Diagnostic-assist tools help flag likely-malignant cases for radiologist review. In this context, a **false negative** (missing a malignant tumor) is far costlier than a false positive, so the model is optimized and evaluated on **recall for the malignant class**, not raw accuracy.

## Dataset

[UCI Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) (`dataset/wdbc.data`) — 569 samples, 30 numeric features derived from digitized images of fine needle aspirate (FNA) of breast masses, binary target (M = malignant, B = benign). No missing values.

Encoding used throughout this project: **malignant = 0, benign = 1**.

## Approach

1. **EDA & correlation analysis** (`EDA_01.ipynb`) — loaded raw WDBC data, checked class balance, ran correlation analysis against the target to confirm signal and rule out leakage, visualized class separability on top features.
2. **Data loading & split** (`src/split_data.py`) — loads raw CSV, drops `id`, encodes diagnosis, performs stratified 80/20 train/test split to preserve class ratio.
3. **Pipeline** (`src/pipeline.py`) — `StandardScaler` + `LogisticRegression(class_weight="balanced")` bundled into a single `sklearn.Pipeline`, preventing preprocessing leakage and shipping as one deployable object.
4. **Training** (`src/train.py`) — fits the pipeline on the training split.
5. **Evaluation** (`src/evaluate.py`) — reports precision, recall, F1, ROC-AUC, and confusion matrix, with **recall on the malignant class as the primary metric**.
6. **Persistence** (`src/save_model.py`) — serializes the trained pipeline with `joblib`, includes a reload sanity check.
7. **Orchestration** (`src/main.py`) — single entry point that runs train → evaluate → save → threshold check end-to-end.

## Results

| Metric | Score |
|---|---|
| Recall (malignant) | 0.976 |
| ROC-AUC | 0.995 |
| Accuracy | 0.96 |

Only 1 false negative out of 42 malignant cases in the test set. Confusion matrix saved to `reports/confusion_matrix.png`.

## Project Structure

```
├── EDA_01.ipynb              # Exploratory data analysis + correlation
├── dataset/
│   ├── wdbc.data              # Raw UCI dataset
│   └── wdbc.names             # Dataset description
├── src/
│   ├── split_data.py          # Load, clean, encode, stratified split
│   ├── pipeline.py            # Scaler + LogisticRegression pipeline
│   ├── train.py                # Training script
│   ├── evaluate.py             # Metrics + confusion matrix
│   ├── save_model.py           # joblib persistence + reload check
│   └── main.py                  # End-to-end orchestrator
├── models/
│   └── breast_cancer_pipeline.joblib
├── reports/
│   └── confusion_matrix.png
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

```bash
python -m venv breastcancer
breastcancer\Scripts\activate      # macOS/Linux: source breastcancer/bin/activate
pip install -r requirements.txt
```

## Running the pipeline

```bash
python -m src.main
```

This trains the model, evaluates it, saves it, and logs whether it meets the recall threshold for deployment (>= 0.90 malignant recall).

Individual stages can also be run separately:

```bash
python -m src.split_data     # verify data loading + split
python -m src.pipeline       # verify pipeline structure
python -m src.train          # train only
python -m src.evaluate       # train + evaluate
python -m src.save_model     # train + save + reload check
```

## Loading the saved model

```python
import joblib
pipeline = joblib.load("models/breast_cancer_pipeline.joblib")
prediction = pipeline.predict(new_sample_df)  # raw, unscaled input — pipeline handles scaling
```

## Design decisions worth noting

- **`class_weight="balanced"`** compensates for the ~63/37 class imbalance without manual resampling.
- **`stratify=y`** in the train/test split preserves class ratio in both sets — critical on a dataset this small.
- **Scaler lives inside the Pipeline**, not applied before the split — prevents test-set statistics leaking into training.
- **`id` column dropped** — not a predictive feature, just a patient identifier.

## Next steps

- Cross-validation instead of a single train/test split
- Baseline comparison against RandomForest / XGBoost
- Threshold tuning on `predict_proba` to push recall further if needed