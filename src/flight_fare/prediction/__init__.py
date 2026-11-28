"""Flight fare prediction package."""

from src.flight_fare.prediction.prediction_service import predict_fare
from src.flight_fare.prediction.model_loader import (
    load_model_and_preprocessor,
    get_model_metadata,
    normalize_model_key,
    get_project_root,
)
from src.flight_fare.prediction.input_validation import (
    validate_prediction_inputs,
    AIRLINES,
    CITIES,
    STOP_CATEGORIES,
    CABIN_CLASSES,
)
from src.flight_fare.prediction.feature_transformer import (
    build_raw_feature_dict,
    transform_features,
    CANONICAL_START_DATE,
)
from src.flight_fare.prediction.prediction_utils import (
    parse_clock_hour,
    parse_travel_date,
    parse_stop_count,
    format_currency_inr,
)

__all__ = [
    "predict_fare",
    "load_model_and_preprocessor",
    "get_model_metadata",
    "normalize_model_key",
    "get_project_root",
    "validate_prediction_inputs",
    "AIRLINES",
    "CITIES",
    "STOP_CATEGORIES",
    "CABIN_CLASSES",
    "build_raw_feature_dict",
    "transform_features",
    "CANONICAL_START_DATE",
    "parse_clock_hour",
    "parse_travel_date",
    "parse_stop_count",
    "format_currency_inr",
]
