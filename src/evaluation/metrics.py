
import numpy as np
import pandas as pd


def calculate_regression_metrics(actual, predicted):
    """
    Calculate regression evaluation metrics.

    Returns:
        R2, MAE, RMSE, Median Absolute Error and WAPE.
    """

    actual = np.asarray(actual, dtype=float).ravel()
    predicted = np.asarray(predicted, dtype=float).ravel()

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted lengths must match.")

    if len(actual) == 0:
        raise ValueError("Cannot evaluate empty predictions.")

    if not np.isfinite(actual).all():
        raise ValueError("Actual values contain invalid numbers.")

    if not np.isfinite(predicted).all():
        raise ValueError("Predictions contain invalid numbers.")

    errors = actual - predicted
    absolute_errors = np.abs(errors)

    mae = np.mean(absolute_errors)
    rmse = np.sqrt(np.mean(errors ** 2))
    median_absolute_error = np.median(absolute_errors)

    total_variation = np.sum((actual - actual.mean()) ** 2)

    if total_variation == 0:
        r2 = np.nan
    else:
        r2 = 1 - (
            np.sum(errors ** 2) / total_variation
        )

    total_actual = np.sum(np.abs(actual))

    wape = (
        np.sum(absolute_errors) / total_actual * 100
        if total_actual > 0
        else np.nan
    )

    return {
        "R2": float(r2),
        "MAE": float(mae),
        "RMSE": float(rmse),
        "Median_AE": float(median_absolute_error),
        "WAPE_Percent": float(wape),
    }


def evaluate_by_group(
    actual,
    predicted,
    groups,
    group_name="group",
):
    """Calculate regression metrics separately for each group."""

    actual = np.asarray(actual, dtype=float).ravel()
    predicted = np.asarray(predicted, dtype=float).ravel()
    groups = np.asarray(groups)

    if not (
        len(actual) == len(predicted) == len(groups)
    ):
        raise ValueError("Input lengths must match.")

    results = []

    for group in pd.unique(groups):

        mask = pd.isna(groups) if pd.isna(group) else groups == group

        if mask.sum() == 0:
            continue

        metrics = calculate_regression_metrics(
            actual[mask],
            predicted[mask],
        )

        results.append({
            group_name: group,
            "observations": int(mask.sum()),
            **metrics,
        })

    return pd.DataFrame(results)
