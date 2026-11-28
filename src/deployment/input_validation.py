"""Input validation backward-compatibility adapter delegating to src.flight_fare.prediction."""

from __future__ import annotations

from typing import Any, Dict, List
from src.flight_fare.prediction.input_validation import (
    validate_prediction_inputs,
    AIRLINES,
    CITIES,
    STOP_CATEGORIES,
    CABIN_CLASSES,
)


def validate_inputs(inputs: Dict[str, Any], model_name: str) -> List[str]:
    """Validate user inputs before feature generation and inference."""
    return validate_prediction_inputs(inputs, model_name)


__all__ = [
    "validate_inputs",
    "AIRLINES",
    "CITIES",
    "STOP_CATEGORIES",
    "CABIN_CLASSES",
]
