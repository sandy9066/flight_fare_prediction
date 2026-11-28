
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(".")
SPLIT_DIR = ROOT / "data/processed/splits"
PRED_DIR = ROOT / "reports/model_development/random_forest_tuning"
OUTPUT_DIR = ROOT / "reports/model_development/full_validation_diagnostics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["business", "economy", "combined"]

GROUP_COLUMNS = [
    "cabin_class",
    "airline",
    "route",
    "from",
    "to",
]


def find_target_column(df):
    for column in ["price_numeric", "actual_fare", "price"]:
        if column in df.columns:
            return column

    raise ValueError("Could not identify the actual fare column.")


def error_metrics(group):
    actual = group["actual_fare"].to_numpy(dtype=float)
    predicted = group["predicted_fare"].to_numpy(dtype=float)
    residual = predicted - actual
    absolute = np.abs(residual)

    total_actual = np.sum(np.abs(actual))

    return pd.Series({
        "observations": len(group),
        "MAE": np.mean(absolute),
        "RMSE": np.sqrt(np.mean(residual ** 2)),
        "Median_AE": np.median(absolute),
        "Mean_Residual": np.mean(residual),
        "P90_Absolute_Error": np.percentile(absolute, 90),
        "P95_Absolute_Error": np.percentile(absolute, 95),
        "Maximum_Absolute_Error": np.max(absolute),
        "WAPE_Percent": (
            np.sum(absolute) / total_actual * 100
            if total_actual != 0 else np.nan
        ),
    })


def save_group_report(df, column, dataset):
    if column not in df.columns:
        return

    grouped = (
        df.groupby(column, dropna=False)
        .apply(error_metrics, include_groups=False)
        .reset_index()
    )

    grouped = grouped[grouped["observations"] >= 50]

    grouped = grouped.sort_values(
        "MAE", ascending=False
    )

    grouped.to_csv(
        OUTPUT_DIR / f"{dataset}_by_{column}.csv",
        index=False
    )

    print(f"\nHIGHEST MAE BY {column.upper()}")
    print(grouped.head(10).to_string(index=False))


def analyse_dataset(dataset):

    print("\n" + "=" * 70)
    print(f"FULL VALIDATION DIAGNOSTICS: {dataset.upper()}")
    print("=" * 70)

    validation_path = SPLIT_DIR / f"{dataset}_validation.csv"
    prediction_path = PRED_DIR / f"{dataset}_best_predictions.csv"

    validation = pd.read_csv(
        validation_path,
        low_memory=False
    )

    predictions = pd.read_csv(
        prediction_path,
        low_memory=False
    )

    if len(validation) != len(predictions):
        raise ValueError(
            f"{dataset}: row count mismatch: "
            f"{len(validation)} validation rows, "
            f"{len(predictions)} predictions."
        )

    target_column = find_target_column(validation)

    actual_from_validation = pd.to_numeric(
        validation[target_column], errors="coerce"
    ).to_numpy(dtype=float)

    actual_from_predictions = pd.to_numeric(
        predictions["actual_fare"], errors="coerce"
    ).to_numpy(dtype=float)

    # Confirm that predictions and validation rows are aligned.
    if not np.allclose(
        actual_from_validation,
        actual_from_predictions,
        rtol=1e-7,
        atol=1e-5,
        equal_nan=False
    ):
        raise ValueError(
            f"{dataset}: actual fares do not match row by row. "
            "Do not continue until alignment is investigated."
        )

    df = validation.copy()

    df["actual_fare"] = actual_from_predictions
    df["predicted_fare"] = pd.to_numeric(
        predictions["predicted_fare"],
        errors="coerce"
    )

    df["residual"] = (
        df["predicted_fare"] - df["actual_fare"]
    )

    df["absolute_error"] = df["residual"].abs()

    df["percentage_error"] = np.where(
        df["actual_fare"] != 0,
        df["absolute_error"] / df["actual_fare"] * 100,
        np.nan
    )

    df["prediction_direction"] = np.select(
        [
            df["residual"] > 0,
            df["residual"] < 0
        ],
        [
            "Overprediction",
            "Underprediction"
        ],
        default="Exact prediction"
    )

    # Overall metrics.
    overall = error_metrics(df).to_frame().T

    overall.to_csv(
        OUTPUT_DIR / f"{dataset}_overall_metrics.csv",
        index=False
    )

    print("\nOVERALL VALIDATION PERFORMANCE")
    print(overall.to_string(index=False))

    # Fare-band analysis across all observations.
    df["fare_band"] = pd.qcut(
        df["actual_fare"],
        q=5,
        duplicates="drop"
    )

    fare_report = (
        df.groupby("fare_band", observed=True)
        .apply(error_metrics, include_groups=False)
        .reset_index()
    )

    fare_report.to_csv(
        OUTPUT_DIR / f"{dataset}_by_fare_band.csv",
        index=False
    )

    print("\nERROR BY ACTUAL FARE BAND")
    print(fare_report.to_string(index=False))

    # Overprediction and underprediction counts.
    direction = (
        df["prediction_direction"]
        .value_counts()
        .rename_axis("prediction_direction")
        .reset_index(name="observations")
    )

    direction.to_csv(
        OUTPUT_DIR / f"{dataset}_prediction_direction.csv",
        index=False
    )

    print("\nPREDICTION DIRECTION")
    print(direction.to_string(index=False))

    # Airline, route and cabin-class analysis.
    for column in GROUP_COLUMNS:
        save_group_report(df, column, dataset)

    # Date analysis.
    date_column = next(
        (
            column for column in ["date", "travel_date"]
            if column in df.columns
        ),
        None
    )

    if date_column:
        df[date_column] = pd.to_datetime(
            df[date_column],
            format="%d-%m-%Y",
            errors="coerce"
        )

        date_report = (
            df.groupby(date_column)
            .apply(error_metrics, include_groups=False)
            .reset_index()
            .sort_values(date_column)
        )

        date_report.to_csv(
            OUTPUT_DIR / f"{dataset}_by_date.csv",
            index=False
        )

        print("\nERROR BY TRAVEL DATE")
        print(date_report.to_string(index=False))

    # Save the complete validation error records.
    df.to_csv(
        OUTPUT_DIR / f"{dataset}_complete_error_records.csv",
        index=False
    )

    print(f"\nSaved reports to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    for dataset in DATASETS:
        analyse_dataset(dataset)

    print("\nAll full-validation diagnostics completed.")
