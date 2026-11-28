
from pathlib import Path

import pandas as pd
import numpy as np

from src.evaluation.metrics import calculate_regression_metrics


def analyse_combined_by_class(project_root):
    report_dir = (
        project_root
        / "reports"
        / "model_development"
        / "random_forest"
    )

    split_dir = project_root / "data" / "processed" / "splits"

    predictions = pd.read_csv(
        report_dir / "combined_rf_predictions.csv"
    )

    validation = pd.read_csv(
        split_dir / "combined_validation.csv",
        low_memory=False,
    )

    if "cabin_class" not in validation.columns:
        raise ValueError("cabin_class is missing from validation data.")

    if len(predictions) != len(validation):
        raise ValueError(
            "Prediction and validation row counts do not match."
        )

    predictions["cabin_class"] = (
        validation["cabin_class"].reset_index(drop=True)
    )

    results = []

    for cabin_class, group in predictions.groupby(
        "cabin_class",
        dropna=False,
    ):
        metrics = calculate_regression_metrics(
            group["actual_fare"].to_numpy(),
            group["predicted_fare"].to_numpy(),
        )

        results.append({
            "cabin_class": cabin_class,
            "observations": len(group),
            **metrics,
        })

    class_results = pd.DataFrame(results)

    class_results.to_csv(
        report_dir / "combined_performance_by_class.csv",
        index=False,
    )

    print("\nCOMBINED MODEL PERFORMANCE BY CABIN CLASS")
    print(class_results.to_string(index=False))


def inspect_feature_importance(project_root):
    report_dir = (
        project_root
        / "reports"
        / "model_development"
        / "random_forest"
    )

    for dataset in ["business", "economy", "combined"]:
        path = report_dir / f"{dataset}_feature_importance.csv"

        importance = pd.read_csv(path)

        print(f"\nTOP 15 FEATURES: {dataset.upper()}")

        print(
            importance.head(15).to_string(index=False)
        )


def main():
    project_root = Path(__file__).resolve().parents[2]

    analyse_combined_by_class(project_root)
    inspect_feature_importance(project_root)


if __name__ == "__main__":
    main()
