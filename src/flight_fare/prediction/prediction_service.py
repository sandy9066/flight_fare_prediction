"""Core prediction service orchestrating validation, transformation, inference, and result formatting."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict

import numpy as np

from src.flight_fare.prediction.feature_transformer import (
    CANONICAL_START_DATE,
    transform_features,
)
from src.flight_fare.prediction.input_validation import validate_prediction_inputs
from src.flight_fare.prediction.model_loader import (
    get_model_metadata,
    load_model_and_preprocessor,
    normalize_model_key,
)
from src.flight_fare.prediction.prediction_utils import (
    parse_stop_count,
    parse_travel_date,
)

CANONICAL_END_DATE = date(2022, 3, 31)


def predict_fare(inputs: Dict[str, Any], cabin_class_or_model: str) -> Dict[str, Any]:
    """
    Validate inputs, transform features with the fitted preprocessor, and predict fare.

    Args:
        inputs: Flight parameters dictionary.
        cabin_class_or_model: 'business', 'economy', 'combined', or cabin name.

    Returns:
        Structured prediction result dictionary.

    Raises:
        ValueError: When inputs fail validation or produce non-finite outputs.
    """
    model_key = normalize_model_key(cabin_class_or_model)

    # 1. Input validation
    errors = validate_prediction_inputs(inputs, model_key)
    if errors:
        raise ValueError("\n".join(errors))

    # 2. Model & preprocessor loading
    model, preprocessor_pkg = load_model_and_preprocessor(model_key)
    metadata = get_model_metadata(model_key)

    # 3. Feature transformation
    transformed_matrix, raw_feature_df = transform_features(
        inputs, model_key, preprocessor_pkg
    )

    # 4. Model inference
    raw_prediction = model.predict(transformed_matrix)
    pred_array = np.asarray(raw_prediction).ravel()

    if len(pred_array) == 0:
        raise ValueError("Model returned an empty prediction array.")

    fare_value = float(pred_array[0])

    if not np.isfinite(fare_value):
        raise ValueError(f"Model generated a non-finite fare prediction: {fare_value}")

    # Enforce non-negative fare
    if fare_value < 0:
        fare_value = 0.0

    # 5. Extract metadata & warnings
    travel_date = parse_travel_date(
        inputs.get("travel_date") or inputs.get("date")
    )
    warnings = []
    if not (CANONICAL_START_DATE <= travel_date <= CANONICAL_END_DATE):
        warnings.append(
            f"The selected travel date ({travel_date.isoformat()}) is outside the model's "
            f"historical training window ({CANONICAL_START_DATE.isoformat()} to {CANONICAL_END_DATE.isoformat()}). "
            "This prediction is a temporal extrapolation."
        )

    origin = inputs.get("origin") or inputs.get("source_city") or inputs.get("from")
    destination = inputs.get("destination") or inputs.get("destination_city") or inputs.get("to")
    airline = inputs.get("airline")

    stop_val = (
        inputs.get("stop_category")
        if "stop_category" in inputs
        else inputs.get("stop_count")
    )
    if stop_val is None and "stop" in inputs:
        stop_val = inputs["stop"]
    stop_count = parse_stop_count(stop_val)

    if model_key == "business":
        cabin_class = "Business"
    elif model_key == "economy":
        cabin_class = "Economy"
    else:
        cabin_class = inputs.get("cabin_class", "Combined")

    return {
        "status": "SUCCESS",
        "predicted_fare": round(fare_value, 2),
        "currency": "INR",
        "model": model_key,
        "model_name": metadata["model_name"],
        "feature_configuration": metadata["feature_configuration"],
        "cabin_class": cabin_class,
        "airline": airline,
        "origin": origin,
        "destination": destination,
        "travel_date": travel_date.isoformat(),
        "duration_minutes": float(inputs.get("duration_minutes") or inputs.get("duration")),
        "departure_time": str(inputs.get("departure_time") or inputs.get("dep_time")),
        "arrival_time": str(inputs.get("arrival_time") or inputs.get("arr_time")),
        "stop_count": stop_count,
        "reference_metrics": {
            "mae": metadata["mae"],
            "rmse": metadata["rmse"],
            "r2": metadata["r2"],
            "test_rows": metadata["test_rows"],
        },
        "warnings": warnings,
        "transformed_feature_count": transformed_matrix.shape[1],
    }
