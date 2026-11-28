"""Model loader backward-compatibility adapter delegating to src.flight_fare.prediction."""

from __future__ import annotations

from typing import Any
from src.flight_fare.prediction.model_loader import (
    load_model_and_preprocessor,
    normalize_model_key,
    get_model_metadata,
    get_project_root,
)


def load_model(model_name: str) -> Any:
    """Load the authoritative model estimator for the specified model key."""
    model, _ = load_model_and_preprocessor(model_name)
    return model


__all__ = [
    "load_model",
    "load_model_and_preprocessor",
    "normalize_model_key",
    "get_model_metadata",
    "get_project_root",
]
