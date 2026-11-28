"""Prediction engine backward-compatibility adapter delegating to src.flight_fare.prediction."""

from __future__ import annotations

from typing import Any, Dict
from src.flight_fare.prediction.prediction_service import predict_fare

__all__ = ["predict_fare"]
