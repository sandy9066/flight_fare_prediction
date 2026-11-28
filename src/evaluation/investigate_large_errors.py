
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(".")
DATASETS = ["business", "economy", "combined"]

ERROR_ROOT = ROOT / "reports/model_development/error_analysis"
SPLIT_ROOT = ROOT / "data/processed/splits"

OUTPUT = ROOT / "reports/model_development/error_investigation"
OUTPUT.mkdir(parents=True, exist_ok=True)


def investigate(dataset):

    print(f"\n{'=' * 65}")
    print(f"{dataset.upper()} ERROR INVESTIGATION")
    print("=" * 65)

    error_file = (
        ERROR_ROOT / dataset / "largest_100_prediction_errors.csv"
    )

    validation_file = SPLIT_ROOT / f"{dataset}_validation.csv"

    errors = pd.read_csv(error_file, low_memory=False)
    validation = pd.read_csv(validation_file, low_memory=False)

    # Verify that the error records contain the expected fields.
    required = [
        "actual_fare",
        "predicted_fare",
        "absolute_error",
        "percentage_error",
    ]

    missing = [c for c in required if c not in errors.columns]

    if missing:
        raise ValueError(f"Missing error columns: {missing}")

    # Inspect the full top-error records.
    print("\nTOP 15 ERRORS: AVAILABLE FEATURES")

    print(errors.head(15).to_string(index=False))

    # Error distribution by actual fare.
    errors["fare_band"] = pd.qcut(
        errors["actual_fare"],
        q=5,
        duplicates="drop"
    )

    fare_summary = (
        errors.groupby("fare_band", observed=True)
        .agg(
            observations=("absolute_error", "size"),
            mean_actual_fare=("actual_fare", "mean"),
            MAE=("absolute_error", "mean"),
            maximum_error=("absolute_error", "max"),
            mean_percentage_error=("percentage_error", "mean"),
        )
        .reset_index()
    )

    # Date analysis, if travel date is available.
    date_column = next(
        (c for c in ["date", "travel_date"] if c in errors.columns),
        None
    )

    if date_column:
        errors[date_column] = pd.to_datetime(
            errors[date_column], errors="coerce"
        )

        date_summary = (
            errors.groupby(date_column)
            .agg(
                observations=("absolute_error", "size"),
                MAE=("absolute_error", "mean"),
                maximum_error=("absolute_error", "max"),
            )
            .reset_index()
            .sort_values("MAE", ascending=False)
        )

        date_summary.to_csv(
            OUTPUT / f"{dataset}_error_by_date.csv",
            index=False
        )

    # Numeric feature analysis.
    numeric_features = [
        "duration_minutes",
        "stop_count",
        "departure_hour",
        "arrival_hour",
        "actual_fare",
    ]

    available_numeric = [
        c for c in numeric_features if c in errors.columns
    ]

    feature_correlations = (
        errors[available_numeric + ["absolute_error"]]
        .corr(numeric_only=True)["absolute_error"]
        .sort_values(ascending=False)
        .reset_index()
    )

    # Save reports.
    fare_summary.to_csv(
        OUTPUT / f"{dataset}_error_by_fare_band.csv",
        index=False
    )

    feature_correlations.to_csv(
        OUTPUT / f"{dataset}_error_feature_correlations.csv",
        index=False
    )

    print("\nERROR BY FARE BAND")
    print(fare_summary.to_string(index=False))

    print("\nCORRELATION WITH ABSOLUTE ERROR")
    print(feature_correlations.to_string(index=False))

    print(f"\nReports saved in: {OUTPUT.resolve()}")


if __name__ == "__main__":
    for dataset in DATASETS:
        investigate(dataset)
