
from pathlib import Path

import pandas as pd


DATASETS = ["business", "economy", "combined"]


def load_results(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing results file: {path}")

    return pd.read_csv(path)


def main():
    root = Path(__file__).resolve().parents[2]

    reports = root / "reports/model_development"

    baseline = load_results(
        reports / "baseline/baseline_model_comparison.csv"
    )

    linear = load_results(
        reports / "linear_regression/linear_regression_comparison.csv"
    )

    gradient = load_results(
        reports / "gradient_boosting/gradient_boosting_comparison.csv"
    )

    rf_tuning_dir = reports / "random_forest_tuning"

    comparison_rows = []

    for dataset in DATASETS:

        # Best constant baseline by MAE.
        baseline_best = (
            baseline[baseline["dataset"] == dataset]
            .sort_values("MAE")
            .iloc[0]
        )

        comparison_rows.append({
            "dataset": dataset,
            "model": baseline_best["model"],
            "R2": baseline_best["R2"],
            "MAE": baseline_best["MAE"],
            "RMSE": baseline_best["RMSE"],
            "WAPE_Percent": baseline_best["WAPE_Percent"],
        })

        # Linear Regression.
        linear_row = linear[
            linear["dataset"] == dataset
        ].iloc[0]

        comparison_rows.append({
            "dataset": dataset,
            "model": "linear_regression",
            "R2": linear_row["R2"],
            "MAE": linear_row["MAE"],
            "RMSE": linear_row["RMSE"],
            "WAPE_Percent": linear_row["WAPE_Percent"],
        })

        # Random Forest: best configuration by MAE.
        rf_results = load_results(
            rf_tuning_dir / f"{dataset}_tuning_results.csv"
        )

        rf_best = rf_results.sort_values(
            ["MAE", "RMSE"]
        ).iloc[0]

        comparison_rows.append({
            "dataset": dataset,
            "model": f"random_forest_{rf_best['config']}",
            "R2": rf_best["R2"],
            "MAE": rf_best["MAE"],
            "RMSE": rf_best["RMSE"],
            "WAPE_Percent": rf_best["WAPE_Percent"],
        })

        # Gradient Boosting.
        gradient_row = gradient[
            gradient["dataset"] == dataset
        ].iloc[0]

        comparison_rows.append({
            "dataset": dataset,
            "model": "hist_gradient_boosting",
            "R2": gradient_row["R2"],
            "MAE": gradient_row["MAE"],
            "RMSE": gradient_row["RMSE"],
            "WAPE_Percent": gradient_row["WAPE_Percent"],
        })

    comparison = pd.DataFrame(comparison_rows)

    comparison = comparison.sort_values(
        ["dataset", "MAE"]
    )

    output_dir = reports / "model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        output_dir / "complete_model_comparison.csv",
        index=False,
    )

    print("\nCOMPLETE MODEL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nBEST MODEL BY DATASET (LOWEST MAE)")

    for dataset in DATASETS:
        best = (
            comparison[comparison["dataset"] == dataset]
            .sort_values("MAE")
            .iloc[0]
        )

        print(
            f"{dataset.upper()}: {best['model']} | "
            f"MAE={best['MAE']:.2f} | "
            f"R2={best['R2']:.4f}"
        )

    print(f"\nSaved comparison to: {output_dir}")


if __name__ == "__main__":
    main()
