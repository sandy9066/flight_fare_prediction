
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "data" / "processed" / "splits"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "model_development" / "feature_experiments"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["business", "economy", "combined"]

TARGET = "price_numeric"

BASE_NUMERIC = [
    "duration_minutes",
    "departure_time_sin",
    "departure_time_cos",
    "arrival_time_sin",
    "arrival_time_cos",
    "weekday_sin",
    "weekday_cos",
]

BASE_CATEGORICAL = [
    "airline",
    "from",
    "to",
    "stop_category",
]

FEATURE_CONFIGS = {
    "baseline_origin_destination": {
        "numeric": BASE_NUMERIC,
        "categorical": BASE_CATEGORICAL,
    },

    "route_based": {
        "numeric": BASE_NUMERIC,
        "categorical": [
            "airline",
            "route",
            "stop_category",
        ],
    },

    "numeric_stop_count": {
        "numeric": BASE_NUMERIC + ["stop_count"],
        "categorical": [
            "airline",
            "from",
            "to",
        ],
    },

    "calendar_enhanced": {
        "numeric": BASE_NUMERIC + [
            "travel_month",
            "travel_day",
            "is_weekend",
        ],
        "categorical": BASE_CATEGORICAL,
    },
}


def create_encoder():
    """Support both older and newer sklearn versions."""

    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=True,
        )


def create_pipeline(numeric_features, categorical_features):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", create_encoder()),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    model = RandomForestRegressor(
        n_estimators=120,
        max_features=1.0,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", model),
    ])


def calculate_metrics(actual, predicted):

    return {
        "r2": r2_score(actual, predicted),
        "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
    }


def load_split(dataset, split):

    path = SPLIT_DIR / f"{dataset}_{split}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path, low_memory=False)


def main():

    print("=" * 70)
    print("FLIGHT FARE PREDICTION - FEATURE EXPERIMENTS")
    print("=" * 70)

    results = []
    subgroup_results = []

    for dataset in DATASETS:

        print(f"\n{'=' * 60}")
        print(f"DATASET: {dataset.upper()}")
        print("=" * 60)

        train = load_split(dataset, "train")
        validation = load_split(dataset, "validation")

        if train[TARGET].isna().any():
            raise ValueError(f"{dataset}: Missing training targets")

        if validation[TARGET].isna().any():
            raise ValueError(f"{dataset}: Missing validation targets")

        # Cabin class is relevant for the combined model.
        extra_categorical = (
            ["cabin_class"] if dataset == "combined" else []
        )

        y_train = train[TARGET]
        y_validation = validation[TARGET]

        best_r2 = -np.inf
        best_configuration = None

        for config_name, config in FEATURE_CONFIGS.items():

            numeric = config["numeric"]
            categorical = config["categorical"] + extra_categorical

            required = numeric + categorical

            missing_columns = [
                col for col in required
                if col not in train.columns
                or col not in validation.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing features in {dataset}: {missing_columns}"
                )

            X_train = train[required]
            X_validation = validation[required]

            print(f"\nExperiment: {config_name}")

            pipeline = create_pipeline(numeric, categorical)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_validation)

            metrics = calculate_metrics(
                y_validation,
                predictions,
            )

            result = {
                "dataset": dataset,
                "configuration": config_name,
                "feature_count_before_encoding": len(required),
                "train_rows": len(train),
                "validation_rows": len(validation),
                **metrics,
            }

            results.append(result)

            print(
                f"R2: {metrics['r2']:.4f} | "
                f"MAE: {metrics['mae']:.2f} | "
                f"RMSE: {metrics['rmse']:.2f}"
            )

            # Evaluate combined predictions separately
            # for Business and Economy observations.
            if dataset == "combined":

                for cabin in ["Business", "Economy"]:

                    mask = (
                        validation["cabin_class"]
                        .astype(str)
                        .str.lower()
                        == cabin.lower()
                    )

                    if mask.sum() < 2:
                        continue

                    group_metrics = calculate_metrics(
                        y_validation.loc[mask],
                        predictions[mask.to_numpy()],
                    )

                    subgroup_results.append({
                        "configuration": config_name,
                        "cabin_class": cabin,
                        "validation_rows": int(mask.sum()),
                        **group_metrics,
                    })

            if metrics["r2"] > best_r2:

                best_r2 = metrics["r2"]
                best_configuration = config_name

                model_folder = MODEL_DIR / dataset
                model_folder.mkdir(parents=True, exist_ok=True)

                joblib.dump(
                    pipeline,
                    model_folder / "feature_experiment_best.joblib",
                )

        print(
            f"\nBest validation configuration for {dataset}: "
            f"{best_configuration}"
        )

    # Save all experiment results.
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        ["dataset", "r2"],
        ascending=[True, False],
    )

    results_df.to_csv(
        REPORT_DIR / "validation_feature_experiments.csv",
        index=False,
    )

    if subgroup_results:

        pd.DataFrame(subgroup_results).to_csv(
            REPORT_DIR / "combined_validation_by_class.csv",
            index=False,
        )

    print("\n" + "=" * 70)
    print("FEATURE EXPERIMENTS COMPLETED")
    print("=" * 70)

    print(results_df.to_string(index=False))

    print(f"\nReports: {REPORT_DIR}")
    print(f"Models: {MODEL_DIR}")


if __name__ == "__main__":
    main()
