
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import calculate_regression_metrics


TARGET_COLUMN = "price_numeric"
DATASETS = ["business", "economy", "combined"]


def load_target(file_path: Path) -> pd.Series:
    """Load and validate the fare target column."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path, low_memory=False)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found in {file_path.name}"
        )

    target = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    target = target.replace([np.inf, -np.inf], np.nan).dropna()

    if target.empty:
        raise ValueError(f"No valid target values found in {file_path.name}")

    return target.reset_index(drop=True)


def evaluate_baselines(
    dataset_name: str,
    train_path: Path,
    validation_path: Path,
    output_dir: Path,
) -> list[dict]:
    """Evaluate mean and median fare baselines using train and validation data."""

    y_train = load_target(train_path)
    y_validation = load_target(validation_path)

    # Baseline predictions are calculated exclusively from training data.
    baseline_values = {
        "mean_baseline": float(y_train.mean()),
        "median_baseline": float(y_train.median()),
    }

    results = []
    prediction_records = []

    for model_name, prediction_value in baseline_values.items():
        predictions = np.full(
            shape=len(y_validation),
            fill_value=prediction_value,
            dtype=float,
        )

        metrics = calculate_regression_metrics(
            y_validation.to_numpy(),
            predictions,
        )

        results.append({
            "dataset": dataset_name,
            "model": model_name,
            "training_rows": len(y_train),
            "validation_rows": len(y_validation),
            "training_prediction_value": prediction_value,
            **metrics,
        })

        for actual, predicted in zip(y_validation, predictions):
            prediction_records.append({
                "dataset": dataset_name,
                "model": model_name,
                "actual_fare": float(actual),
                "predicted_fare": float(predicted),
                "absolute_error": float(abs(actual - predicted)),
            })

    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_df = pd.DataFrame(prediction_records)
    prediction_df.to_csv(
        output_dir / f"{dataset_name}_baseline_predictions.csv",
        index=False,
    )

    return results


def main():
    project_root = Path(__file__).resolve().parents[2]

    split_dir = project_root / "data" / "processed" / "splits"
    output_dir = (
        project_root
        / "reports"
        / "model_development"
        / "baseline"
    )

    all_results = []

    for dataset_name in DATASETS:
        print(f"\nEvaluating {dataset_name.upper()} dataset...")

        train_path = split_dir / f"{dataset_name}_train.csv"
        validation_path = split_dir / f"{dataset_name}_validation.csv"

        results = evaluate_baselines(
            dataset_name=dataset_name,
            train_path=train_path,
            validation_path=validation_path,
            output_dir=output_dir,
        )

        all_results.extend(results)

        for result in results:
            print(
                f"{result['model']}: "
                f"R2={result['R2']:.4f}, "
                f"MAE={result['MAE']:.2f}, "
                f"RMSE={result['RMSE']:.2f}, "
                f"WAPE={result['WAPE_Percent']:.2f}%"
            )

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        output_dir / "baseline_model_comparison.csv",
        index=False,
    )

    print("\nBaseline evaluation completed.")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
