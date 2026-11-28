"""Feature transformation module applying exact training-time preprocessing."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from src.flight_fare.prediction.model_loader import normalize_model_key
from src.flight_fare.prediction.prediction_utils import (
    compute_cyclical_features,
    compute_weekday_cyclical,
    parse_clock_hour,
    parse_stop_count,
    parse_travel_date,
)

# Canonical training reference date for all date-enhanced chronological pipelines
CANONICAL_START_DATE = date(2022, 2, 11)


def build_raw_feature_dict(inputs: Dict[str, Any], cabin_or_model: str) -> Dict[str, Any]:
    """
    Construct the raw engineered feature values from user inputs.
    Replicates 10_feature_engineering.py and 12_corrected_preprocessing.py.
    """
    model_key = normalize_model_key(cabin_or_model)

    travel_date = parse_travel_date(
        inputs.get("travel_date") or inputs.get("date")
    )

    dep_time = inputs.get("departure_time") or inputs.get("dep_time")
    dep_hour = parse_clock_hour(dep_time)

    arr_time = inputs.get("arrival_time") or inputs.get("arr_time")
    arr_hour = parse_clock_hour(arr_time)

    duration_minutes = float(
        inputs.get("duration_minutes") or inputs.get("duration")
    )

    stop_val = (
        inputs.get("stop_category")
        if "stop_category" in inputs
        else inputs.get("stop_count")
    )
    if stop_val is None and "stop" in inputs:
        stop_val = inputs["stop"]
    stop_count = parse_stop_count(stop_val)

    weekday = travel_date.weekday()

    dep_sin, dep_cos = compute_cyclical_features(dep_hour, 24)
    arr_sin, arr_cos = compute_cyclical_features(arr_hour, 24)
    w_sin, w_cos = compute_weekday_cyclical(weekday)

    origin = (
        inputs.get("origin")
        or inputs.get("source_city")
        or inputs.get("from")
    )
    destination = (
        inputs.get("destination")
        or inputs.get("destination_city")
        or inputs.get("to")
    )
    airline = inputs.get("airline")

    raw_features: Dict[str, Any] = {
        "duration_minutes": duration_minutes,
        "stop_count": stop_count,
        "departure_hour_sin": dep_sin,
        "departure_hour_cos": dep_cos,
        "arrival_hour_sin": arr_sin,
        "arrival_hour_cos": arr_cos,
        "weekday_sin": w_sin,
        "weekday_cos": w_cos,
        "airline": airline,
        "source_city": origin,
        "destination_city": destination,
    }

    # date_enhanced models require days_from_start relative to 2022-02-11
    if model_key in ("economy", "combined"):
        days_from_start = float((travel_date - CANONICAL_START_DATE).days)
        raw_features["days_from_start"] = days_from_start

    # combined model requires cabin_class
    if model_key == "combined":
        cabin_class = inputs.get("cabin_class")
        if not cabin_class:
            raise ValueError("Cabin class ('Business' or 'Economy') is required for the combined model.")
        raw_features["cabin_class"] = cabin_class

    return raw_features


def transform_features(
    inputs: Dict[str, Any],
    cabin_or_model: str,
    preprocessor_pkg: Dict[str, Any],
) -> Tuple[Any, pd.DataFrame]:
    """
    Transform raw flight inputs using the fitted ColumnTransformer.

    Returns:
        (transformed_matrix, raw_feature_dataframe)
    """
    preprocessor = preprocessor_pkg["preprocessor"]
    expected_columns = list(preprocessor.feature_names_in_)

    features_dict = build_raw_feature_dict(inputs, cabin_or_model)

    missing = [c for c in expected_columns if c not in features_dict]
    if missing:
        raise ValueError(
            f"Missing required feature columns for preprocessor: {missing}"
        )

    # Construct DataFrame with exactly the expected feature column order
    row_data = [features_dict[col] for col in expected_columns]
    feature_df = pd.DataFrame([row_data], columns=expected_columns)

    # Ensure correct dtypes
    for col in preprocessor_pkg.get("numeric_features", []):
        feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")

    for col in preprocessor_pkg.get("categorical_features", []):
        feature_df[col] = feature_df[col].astype("object")

    # Transform through fitted scikit-learn ColumnTransformer
    transformed = preprocessor.transform(feature_df)

    # Validate output matrix
    values = transformed.data if sparse.issparse(transformed) else np.asarray(transformed)
    if not np.isfinite(values).all():
        raise ValueError("Transformed feature matrix contains non-finite values.")

    return transformed, feature_df
