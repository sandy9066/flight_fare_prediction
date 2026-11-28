
"""
Final chronological test evaluation.

Evaluates the three frozen tuned Random Forest models.
Loads one model at a time to reduce memory usage.
Does not retrain models or access validation data.
"""

from pathlib import Path
import argparse
import gc
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "processed" / "splits"
OUTPUT_DIR = ROOT / "reports" / "final_evaluation"

DATASETS = ["business", "economy", "combined"]

TARGET = "price_numeric"
BATCH_SIZE = 2000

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


def section(message):
    print("\n" + "=" * 65, flush=True)
    print(message, flush=True)
    print("=" * 65, flush=True)


def get_features(dataset):
    categorical = CATEGORICAL_FEATURES.copy()

    if dataset == "combined":
        categorical.append("cabin_class")

    return NUMERIC_FEATURES + categorical


def evaluate_dataset(dataset):

    start_time = time.time()

    section(f"FINAL TEST EVALUATION: {dataset.upper()}")

    model_path = (
        MODEL_DIR / dataset /
        f"{dataset}_random_forest_tuned.joblib"
    )

    test_path = DATA_DIR / f"{dataset}_test.csv"

    output = OUTPUT_DIR / dataset
    output.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Load test data
    # --------------------------------------------------------

    print("Loading test dataset...", flush=True)

    test = pd.read_csv(test_path, low_memory=False)

    features = get_features(dataset)

    required_columns = features + [TARGET]

    missing = [
        column for column in required_columns
        if column not in test.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset}: missing required columns: {missing}"
        )

    y = pd.to_numeric(test[TARGET], errors="coerce")

    if y.isna().any():
        raise ValueError(
            f"{dataset}: target contains missing or invalid values."
        )

    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError(
            f"{dataset}: target contains non-finite values."
        )

    X = test[features].copy()

    print(f"Test observations: {len(test):,}", flush=True)
    print(f"Predictor features: {len(features)}", flush=True)

    # --------------------------------------------------------
    # Load one model
    # --------------------------------------------------------

    print("Loading tuned Random Forest model...", flush=True)

    model = joblib.load(model_path)

    # Avoid spawning multiple worker processes during prediction.
    if hasattr(model, "named_steps"):
        if "regressor" in model.named_steps:
            model.named_steps["regressor"].set_params(n_jobs=1)

    # --------------------------------------------------------
    # Predict in batches
    # --------------------------------------------------------

    predictions = np.empty(len(test), dtype=np.float64)

    print("Generating test predictions...", flush=True)

    for start in range(0, len(test), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(test))

        batch = X.iloc[start:end]

        predictions[start:end] = model.predict(batch)

        print(
            f"Predicted {end:,}/{len(test):,}",
            flush=True
        )

    actual = y.to_numpy(dtype=float)

    if not np.isfinite(predictions).all():
        raise ValueError(
            f"{dataset}: predictions contain non-finite values."
        )

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    absolute_errors = np.abs(actual - predictions)
    residuals = predictions - actual

    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    median_ae = median_absolute_error(actual, predictions)
    r2 = r2_score(actual, predictions)

    total_actual = np.sum(np.abs(actual))

    wape = (
        np.sum(absolute_errors) / total_actual * 100
        if total_actual != 0
        else np.nan
    )

    metrics = {
        "Dataset": dataset,
        "Test_Observations": len(test),
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse,
        "Median_AE": median_ae,
        "WAPE_Percent": wape,
        "Mean_Residual": np.mean(residuals),
        "P90_Absolute_Error": np.percentile(
            absolute_errors, 90
        ),
        "P95_Absolute_Error": np.percentile(
            absolute_errors, 95
        ),
        "Maximum_Absolute_Error": np.max(absolute_errors),
        "Actual_Fare_Mean": np.mean(actual),
        "Predicted_Fare_Mean": np.mean(predictions),
    }

    # --------------------------------------------------------
    # Save prediction records
    # --------------------------------------------------------

    result_columns = [
        column for column in [
            "date",
            "airline",
            "from",
            "to",
            "cabin_class",
            "duration_minutes",
            "stop_count",
            TARGET,
        ]
        if column in test.columns
    ]

    prediction_results = test[result_columns].copy()

    prediction_results["Actual_Fare"] = actual
    prediction_results["Predicted_Fare"] = predictions
    prediction_results["Residual"] = residuals
    prediction_results["Absolute_Error"] = absolute_errors

    prediction_results.to_csv(
        output / "test_predictions.csv",
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        output / "test_metrics.csv",
        index=False
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    section(f"{dataset.upper()} TEST RESULTS")

    for key, value in metrics.items():

        if isinstance(value, (int, np.integer)):
            print(f"{key}: {value:,}", flush=True)

        elif isinstance(value, (float, np.floating)):
            print(f"{key}: {value:,.4f}", flush=True)

        else:
            print(f"{key}: {value}", flush=True)

    print(f"\nSaved results to: {output}", flush=True)

    elapsed = time.time() - start_time

    # Release memory before the next model.
    del model
    del test
    del X
    del y
    del predictions
    del actual
    del prediction_results

    gc.collect()

    print(
        f"Dataset evaluation time: {elapsed:.2f} seconds",
        flush=True
    )

    return metrics


def main(selected_dataset):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics = []

    datasets = (
        DATASETS
        if selected_dataset == "all"
        else [selected_dataset]
    )

    for dataset in datasets:

        result = evaluate_dataset(dataset)
        all_metrics.append(result)

    comparison = pd.DataFrame(all_metrics)

    comparison.to_csv(
        OUTPUT_DIR / "final_test_model_comparison.csv",
        index=False
    )

    section("FINAL TEST MODEL COMPARISON")

    print(
        comparison.to_string(index=False),
        flush=True
    )

    print(
        f"\nComparison saved to: "
        f"{OUTPUT_DIR / 'final_test_model_comparison.csv'}",
        flush=True
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "dataset",
        choices=["business", "economy", "combined", "all"],
        default="all",
        nargs="?",
        help="Dataset to evaluate. Defaults to all three."
    )

    args = parser.parse_args()

    main(args.dataset)
