#Defines the model pipeline: scaler + classifier as one deployable unit.

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    """
    StandardScaler + LogisticRegression bundled together.
    Fitting this on X_train only computes scaler mean/std from
    training data, test data never leaks into preprocessing.
    """
    return Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",   # compensates for 63/37 imbalance
            random_state=RANDOM_STATE,
        )),
    ])


if __name__ == "__main__":
    pipeline = build_pipeline()
    print(pipeline)