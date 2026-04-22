import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_data_from_csv(csv_path: Path):
    """Load the Iris dataset from a CSV file matching the common Kaggle schema."""
    import csv

    feature_rows = []
    labels = []

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {
            "SepalLengthCm",
            "SepalWidthCm",
            "PetalLengthCm",
            "PetalWidthCm",
            "Species",
        }
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                "CSV must include columns: SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm, Species"
            )

        for row in reader:
            feature_rows.append(
                [
                    float(row["SepalLengthCm"]),
                    float(row["SepalWidthCm"]),
                    float(row["PetalLengthCm"]),
                    float(row["PetalWidthCm"]),
                ]
            )
            labels.append(row["Species"])

    X = np.array(feature_rows, dtype=float)
    y = np.array(labels)
    class_names = sorted(np.unique(y))
    return X, y, class_names


def load_data(csv_path: str | None):
    if csv_path:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")
        return load_data_from_csv(path)

    iris = load_iris()
    X = iris.data
    y = iris.target
    class_names = list(iris.target_names)
    return X, y, class_names


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate a classifier for Iris flower species"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional path to Iris CSV file with Sepal/Petal columns and Species",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of dataset reserved for testing (default: 0.2)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    X, y, class_names = load_data(args.csv)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=args.random_state,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

    print("=" * 70)
    print("Iris Flower Species Classification")
    print("=" * 70)
    print(f"Dataset size: {len(X)} samples")
    print(f"Features: sepal length, sepal width, petal length, petal width")
    print(f"Classes: {', '.join(map(str, class_names))}")
    print("-" * 70)
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(
        f"5-Fold Cross-Validation Accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}"
    )
    print("-" * 70)
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("=" * 70)


if __name__ == "__main__":
    main()
