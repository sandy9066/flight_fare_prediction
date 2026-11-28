
from pathlib import Path

import numpy as np
import pandas as pd


DATASETS = ["business", "economy", "combined"]
MIN_GROUP_SIZE = 50


def load_and_validate(dataset, project_root):
    split_dir = project_root / "data/processed/splits"
    prediction_dir = (
        project_root
        / "reports/model_development/random_forest_tuning"
    )

    validation_path = split_dir / f"{dataset}_validation.csv"
    prediction_path = prediction_dir / f"{dataset}_best_predictions.csv"

    validation = pd.read_csv(validation_path, low_memory=False)
    predictions = pd.read_csv(prediction_path)

    if len(validation) != len(predictions):
        raise ValueError(
            f"{dataset}: validation and prediction row counts differ."
        )

    actual = pd.to_numeric(
        validation["price_numeric"], errors="coerce"
    )

    saved_actual = pd.to_numeric(
        predictions["actual_fare"], errors="coerce"
    )

    if not np.allclose(
        actual.to_numpy(),
        saved_actual.to_numpy(),
        equal_nan=True,
    ):
        raise ValueError(
            f"{dataset}: prediction rows do not align with validation rows."
        )

    result = validation.reset_index(drop=True).copy()

    result["actual_fare"] = saved_actual.to_numpy()
    result["predicted_fare"] = predictions[
        "predicted_fare"
    ].to_numpy()

    result["residual"] = (
        result["predicted_fare"] - result["actual_fare"]
    )

    result["absolute_error"] = result["residual"].abs()

    result["percentage_error"] = (
        result["absolute_error"]
        / result["actual_fare"].abs().replace(0, np.nan)
    ) * 100

    return result


def error_summary(df):
    return {
        "observations": len(df),
        "MAE": df["absolute_error"].mean(),
        "RMSE": np.sqrt((df["residual"] ** 2).mean()),
        "Median_AE": df["absolute_error"].median(),
        "Mean_Residual": df["residual"].mean(),
        "Median_Residual": df["residual"].median(),
        "WAPE_Percent": (
            df["absolute_error"].sum()
            / df["actual_fare"].abs().sum()
        ) * 100,
        "P90_Absolute_Error": df["absolute_error"].quantile(0.90),
        "P95_Absolute_Error": df["absolute_error"].quantile(0.95),
        "Maximum_Absolute_Error": df["absolute_error"].max(),
    }


def analyse_groups(df, column, output_path):
    if column not in df.columns:
        return

    grouped = (
        df.groupby(column, dropna=False)
        .apply(
            lambda group: pd.Series(error_summary(group)),
            include_groups=False,
        )
        .reset_index()
    )

    grouped = grouped[
        grouped["observations"] >= MIN_GROUP_SIZE
    ].sort_values(
        "MAE",
        ascending=False,
    )

    grouped.to_csv(output_path, index=False)


def analyse_dataset(dataset, project_root):
    print(f"\n{'=' * 60}")
    print(f"ERROR ANALYSIS: {dataset.upper()}")
    print("=" * 60)

    df = load_and_validate(dataset, project_root)

    output_dir = (
        project_root
        / "reports/model_development/error_analysis"
        / dataset
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Overall error summary.
    summary = pd.DataFrame([error_summary(df)])
    summary.to_csv(output_dir / "overall_error_summary.csv", index=False)

    print("\nOVERALL ERROR SUMMARY")
    print(summary.to_string(index=False))

    # Fare-range analysis using validation actual fares.
    df["fare_band"] = pd.qcut(
        df["actual_fare"],
        q=5,
        duplicates="drop",
    )

    fare_analysis = (
        df.groupby("fare_band", observed=True)
        .apply(
            lambda group: pd.Series(error_summary(group)),
            include_groups=False,
        )
        .reset_index()
    )

    fare_analysis.to_csv(
        output_dir / "error_by_fare_band.csv",
        index=False,
    )

    # Analysis by available business characteristics.
    for column in [
        "cabin_class",
        "airline",
        "route",
    ]:
        analyse_groups(
            df,
            column,
            output_dir / f"error_by_{column}.csv",
        )

    # Largest prediction errors.
    largest_errors = df.nlargest(
        100,
        "absolute_error",
    )

    available_columns = [
        "date",
        "airline",
        "from",
        "to",
        "route",
        "cabin_class",
        "actual_fare",
        "predicted_fare",
        "residual",
        "absolute_error",
        "percentage_error",
    ]

    available_columns = [
        column for column in available_columns
        if column in largest_errors.columns
    ]

    largest_errors[available_columns].to_csv(
        output_dir / "largest_100_prediction_errors.csv",
        index=False,
    )

    # Residual distribution.
    residual_summary = pd.DataFrame({
        "residual": df["residual"]
    }).describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])

    residual_summary.to_csv(
        output_dir / "residual_distribution.csv"
    )

    print("\nERROR ANALYSIS SAVED TO:")
    print(output_dir)


def main():
    project_root = Path(__file__).resolve().parents[2]

    for dataset in DATASETS:
        analyse_dataset(dataset, project_root)

    print("\nAll error analyses completed.")


if __name__ == "__main__":
    main()
