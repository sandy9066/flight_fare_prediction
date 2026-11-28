"""Feature builder backward-compatibility adapter delegating to src.flight_fare.prediction."""

from __future__ import annotations

from typing import Any, Dict
from src.flight_fare.prediction.feature_transformer import build_raw_feature_dict
from src.flight_fare.prediction.prediction_utils import (
    STOP_MAPPING,
    parse_clock_hour,
    parse_stop_count,
)


def parse_time(value: str) -> int:
    """Extract hour and convert to total minutes (for backwards compatibility)."""
    return parse_clock_hour(value) * 60


def build_features(inputs: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """Build raw feature dictionary matching model expectations."""
    return build_raw_feature_dict(inputs, model_name)


__all__ = [
    "build_features",
    "parse_time",
    "STOP_MAPPING",
]
