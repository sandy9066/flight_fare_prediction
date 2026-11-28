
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

# Keep the current model as the reference configuration.
CONFIGURATIONS = [
    {
        "config": "reference",
        "n_estimators": 150,
        "max_features": 0.8,
        "min_samples_leaf": 2,
        "max_depth": None,
    },
    {
        "config": "more_trees",
        "n_estimators": 200,
        "max_features": 0.8,
        "min_samples_leaf": 2,
        "max_depth": None,
    },
    {
        "config": "smaller_leaf",
        "n_estimators": 150,
        "max_features": 0.8,
        "min_samples_leaf": 1,
        "max_depth": None,
    },
    {
        "config": "larger_leaf",
        "n_estimators": 150,
        "max_features": 0.8,
        "min_samples_leaf": 4,
        "max_depth": None,
    },
    {
        "config": "fewer_features",
        "n_estimators": 150,
        "max_features": 0.6,
        "min_samples_leaf": 2,
        "max_depth": None,
    },
    {
        "config": "all_features",
        "n_estimators": 150,
        "max_features": 1.0,
        "min_samples_leaf": 2,
        "max_depth": None,
    },
    {
        "config": "limited_depth",
        "n_estimators": 150,
        "max_features": 0.8,
        "min_samples_leaf": 2,
        "max_depth": 20,
    },
]


def get_features(dataset_name):
    numeric = NUMERIC_FEATURES.copy()
    categorical = CATEGORICAL_FEATURES.copy()

    if dataset_name == "combined":
        categorical.append("cabin_class")

    return numeric, categorical


def load_data(path, features):
    df = pd.read_csv(path, low_memory=False)

    missing = [
        column for column in features + [TARGET]
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")

    X = df[features].copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")

    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)
    valid = y.notna() & np.isfinite(y)

    return (
        X.loc[valid].reset_index(drop=True),
        y.loc[valid].reset_index(drop=True),
    )


def build_pipeline(numeric_features, categorical_features, config):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    regressor = RandomForestRegressor(
        n_estimators=config["n_estimators"],
        max_features=config["max_features"],
        min_samples_leaf=config["min_samples_leaf"],
        max_depth=config["max_depth"],
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])


def tune_dataset(dataset_name, project_root):
    split_dir = project_root / "data/processed/splits"
    model_dir = project_root / "models" / dataset_name

    report_dir = (
        project_root
        / "reports/model_development/random_forest_tuning"
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    numeric_features, categorical_features = get_features(dataset_name)
    features = numeric_features + categorical_features

    X_train, y_train = load_data(
        split_dir / f"{dataset_name}_train.csv",
        features,
    )

    X_validation, y_validation = load_data(
        split_dir / f"{dataset_name}_validation.csv",
        features,
    )

    results = []

    for index, config in enumerate(CONFIGURATIONS, start=1):
        print(
            f"\n{dataset_name.upper()} | "
            f"Configuration {index}/{len(CONFIGURATIONS)}: "
            f"{config['config']}"
        )

        pipeline = build_pipeline(
            numeric_features,
            categorical_features,
            config,
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_validation)

        metrics = calculate_regression_metrics(
            y_validation.to_numpy(),
            predictions,
        )

        result = {
            "dataset": dataset_name,
            **config,
            "training_rows": len(X_train),
            "validation_rows": len(X_validation),
            **metrics,
        }

        results.append(result)

        print(
            f"MAE={metrics['MAE']:.2f} | "
            f"RMSE={metrics['RMSE']:.2f} | "
            f"R2={metrics['R2']:.4f} | "
            f"WAPE={metrics['WAPE_Percent']:.2f}%"
        )

        # Release each non-winning pipeline after evaluation.
        del pipeline

    results_df = pd.DataFrame(results)

    # Lowest MAE is the primary selection criterion.
    # RMSE and R2 are retained for comparison.
    results_df = results_df.sort_values(
        by=["MAE", "RMSE"],
        ascending=[True, True],
    ).reset_index(drop=True)

    results_df.to_csv(
        report_dir / f"{dataset_name}_tuning_results.csv",
        index=False,
    )

    best_config_name = results_df.iloc[0]["config"]

    best_config = next(
        item for item in CONFIGURATIONS
        if item["config"] == best_config_name
    )

    print(f"\nBest configuration: {best_config_name}")

    # Refit the selected configuration on training data only.
    best_model = build_pipeline(
        numeric_features,
        categorical_features,
        best_config,
    )

    best_model.fit(X_train, y_train)

    best_predictions = best_model.predict(X_validation)

    joblib.dump(
        best_model,
        model_dir / f"{dataset_name}_random_forest_tuned.joblib",
    )

    prediction_df = pd.DataFrame({
        "actual_fare": y_validation,
        "predicted_fare": best_predictions,
        "absolute_error": np.abs(
            y_validation.to_numpy() - best_predictions
        ),
    })

    prediction_df.to_csv(
        report_dir / f"{dataset_name}_best_predictions.csv",
        index=False,
    )

    importance = pd.DataFrame({
        "feature": best_model.named_steps[
            "preprocessor"
        ].get_feature_names_out(),
        "importance": best_model.named_steps[
            "regressor"
        ].feature_importances_,
    }).sort_values("importance", ascending=False)

    importance.to_csv(
        report_dir / f"{dataset_name}_best_feature_importance.csv",
        index=False,
    )

    print("\nSelected validation metrics:")
    print(results_df.iloc[0].to_string())


def main():
    project_root = Path(__file__).resolve().parents[2]

    for dataset_name in DATASETS:
        print("\n" + "=" * 60)
        print(f"RANDOM FOREST TUNING: {dataset_name.upper()}")
        print("=" * 60)

        tune_dataset(dataset_name, project_root)

    print("\nAll Random Forest tuning experiments completed.")


if __name__ == "__main__":
    main()
