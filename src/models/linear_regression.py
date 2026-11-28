
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluation.metrics import calculate_regression_metrics


DATASETS = ["business", "economy", "combined"]
TARGET = "price_numeric"

NUMERIC_FEATURES = [
    "duration_minutes",
    "stop_count",
    "departure_time_sin",
    "departure_time_cos",
    "arrival_time_sin",
    "arrival_time_cos",
    "weekday_sin",
    "weekday_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
]

CATEGORICAL_FEATURES = [
    "airline",
    "from",
    "to",
    "stop_category",
]


def get_features(dataset_name):
    """Return feature columns for the selected dataset."""

    numeric = NUMERIC_FEATURES.copy()
    categorical = CATEGORICAL_FEATURES.copy()

    if dataset_name == "combined":
        categorical.append("cabin_class")

    return numeric, categorical


def build_pipeline(numeric_features, categorical_features):
    """Build preprocessing and Linear Regression pipeline."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            ),
        ),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])

    return model


def load_dataset(path, feature_columns):
    """Load selected features and target."""

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path, low_memory=False)

    required_columns = feature_columns + [TARGET]
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {path.name}: {missing_columns}"
        )

    X = df[feature_columns].copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")

    valid = y.notna() & np.isfinite(y)

    return X.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True)


def train_and_evaluate(dataset_name, split_dir, model_dir, report_dir):
    """Train and evaluate Linear Regression."""

    numeric_features, categorical_features = get_features(dataset_name)
    feature_columns = numeric_features + categorical_features

    train_path = split_dir / f"{dataset_name}_train.csv"
    validation_path = split_dir / f"{dataset_name}_validation.csv"

    X_train, y_train = load_dataset(train_path, feature_columns)
    X_validation, y_validation = load_dataset(
        validation_path,
        feature_columns,
    )

    pipeline = build_pipeline(
        numeric_features,
        categorical_features,
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_validation)

    metrics = calculate_regression_metrics(
        y_validation.to_numpy(),
        predictions,
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"{dataset_name}_linear_regression.joblib"
    joblib.dump(pipeline, model_path)

    prediction_df = pd.DataFrame({
        "actual_fare": y_validation,
        "predicted_fare": predictions,
        "absolute_error": np.abs(y_validation - predictions),
    })

    prediction_df.to_csv(
        report_dir / f"{dataset_name}_linear_predictions.csv",
        index=False,
    )

    return {
        "dataset": dataset_name,
        "model": "linear_regression",
        "training_rows": len(X_train),
        "validation_rows": len(X_validation),
        "features": len(feature_columns),
        **metrics,
    }


def main():
    project_root = Path(__file__).resolve().parents[2]

    split_dir = project_root / "data" / "processed" / "splits"
    model_dir = project_root / "models"
    report_dir = (
        project_root
        / "reports"
        / "model_development"
        / "linear_regression"
    )

    results = []

    for dataset_name in DATASETS:
        print(f"\nTraining {dataset_name.upper()} Linear Regression...")

        result = train_and_evaluate(
            dataset_name,
            split_dir,
            model_dir / dataset_name,
            report_dir,
        )

        results.append(result)

        print(
            f"R2: {result['R2']:.4f} | "
            f"MAE: {result['MAE']:.2f} | "
            f"RMSE: {result['RMSE']:.2f} | "
            f"WAPE: {result['WAPE_Percent']:.2f}%"
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        report_dir / "linear_regression_comparison.csv",
        index=False,
    )

    print("\nLinear Regression evaluation completed.")
    print(f"Reports saved to: {report_dir}")


if __name__ == "__main__":
    main()
