
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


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
    numeric = NUMERIC_FEATURES.copy()
    categorical = CATEGORICAL_FEATURES.copy()

    if dataset_name == "combined":
        categorical.append("cabin_class")

    return numeric, categorical


def build_pipeline(numeric_features, categorical_features):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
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

    regressor = RandomForestRegressor(
        n_estimators=150,
        max_features=0.8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])


def load_dataset(path, feature_columns, numeric_features):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path, low_memory=False)

    required_columns = feature_columns + [TARGET]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {path.name}: {missing}"
        )

    X = df[feature_columns].copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")

    for column in numeric_features:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)

    valid = y.notna() & np.isfinite(y)

    return (
        X.loc[valid].reset_index(drop=True),
        y.loc[valid].reset_index(drop=True),
    )


def train_and_evaluate(dataset_name, split_dir, model_dir, report_dir):
    numeric_features, categorical_features = get_features(dataset_name)
    feature_columns = numeric_features + categorical_features

    train_path = split_dir / f"{dataset_name}_train.csv"
    validation_path = split_dir / f"{dataset_name}_validation.csv"

    X_train, y_train = load_dataset(
        train_path,
        feature_columns,
        numeric_features,
    )

    X_validation, y_validation = load_dataset(
        validation_path,
        feature_columns,
        numeric_features,
    )

    pipeline = build_pipeline(
        numeric_features,
        categorical_features,
    )

    print(
        f"Training rows: {len(X_train):,} | "
        f"Validation rows: {len(X_validation):,}"
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_validation)

    metrics = calculate_regression_metrics(
        y_validation.to_numpy(),
        predictions,
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"{dataset_name}_random_forest.joblib"
    joblib.dump(pipeline, model_path)

    prediction_df = pd.DataFrame({
        "actual_fare": y_validation,
        "predicted_fare": predictions,
        "absolute_error": np.abs(
            y_validation.to_numpy() - predictions
        ),
    })

    prediction_df.to_csv(
        report_dir / f"{dataset_name}_rf_predictions.csv",
        index=False,
    )

    # Save feature importance for later interpretation.
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()

    importance_values = (
        pipeline.named_steps["regressor"].feature_importances_
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance_values,
    }).sort_values(
        "importance",
        ascending=False,
    )

    importance_df.to_csv(
        report_dir / f"{dataset_name}_feature_importance.csv",
        index=False,
    )

    return {
        "dataset": dataset_name,
        "model": "random_forest",
        "training_rows": len(X_train),
        "validation_rows": len(X_validation),
        "features_before_encoding": len(feature_columns),
        "n_estimators": 150,
        "max_features": 0.8,
        "min_samples_leaf": 2,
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
        / "random_forest"
    )

    report_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for dataset_name in DATASETS:
        print(f"\n{'=' * 55}")
        print(f"RANDOM FOREST: {dataset_name.upper()}")
        print(f"{'=' * 55}")

        result = train_and_evaluate(
            dataset_name,
            split_dir,
            model_dir / dataset_name,
            report_dir,
        )

        results.append(result)

        print("\nValidation performance:")
        print(f"R2:   {result['R2']:.4f}")
        print(f"MAE:  {result['MAE']:.2f}")
        print(f"RMSE: {result['RMSE']:.2f}")
        print(f"WAPE: {result['WAPE_Percent']:.2f}%")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        report_dir / "random_forest_comparison.csv",
        index=False,
    )

    print("\nRandom Forest evaluation completed.")
    print(f"Reports saved to: {report_dir}")


if __name__ == "__main__":
    main()
