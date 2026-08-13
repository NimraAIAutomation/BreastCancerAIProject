#Splits WDBC data into stratified train/test sets.and
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

COLUMN_NAMES = [
    'id', 'diagnosis',
    'mean_radius', 'mean_texture', 'mean_perimeter', 'mean_area', 'mean_smoothness',
    'mean_compactness', 'mean_concavity', 'mean_concave_points', 'mean_symmetry', 'mean_fractal_dimension',
    'se_radius', 'se_texture', 'se_perimeter', 'se_area', 'se_smoothness',
    'se_compactness', 'se_concavity', 'se_concave_points', 'se_symmetry', 'se_fractal_dimension',
    'worst_radius', 'worst_texture', 'worst_perimeter', 'worst_area', 'worst_smoothness',
    'worst_compactness', 'worst_concavity', 'worst_concave_points', 'worst_symmetry', 'worst_fractal_dimension'
]


def load_data(path: str = "dataset/wdbc.data") -> tuple[pd.DataFrame, pd.Series]:
    """Load and prepare the WDBC dataset."""
    df = pd.read_csv(path, header=None, names=COLUMN_NAMES)
    df = df.drop(columns=['id'])
    df['diagnosis'] = df['diagnosis'].map({'M': 0, 'B': 1})

    X = df.drop(columns=['diagnosis'])
    y = df['diagnosis']
    return X, y


def get_splits(path: str = "dataset/wdbc.data", test_size: float = 0.2):
    X, y = load_data(path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_splits()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Train class balance:\n{y_train.value_counts(normalize=True)}")
    print(f"Test class balance:\n{y_test.value_counts(normalize=True)}")