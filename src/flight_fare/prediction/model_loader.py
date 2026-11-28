"""Model loading and caching module for the revised row-preserving pipeline."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib

# Candidates for project root
_CANDIDATE_ROOTS = [
    Path(os.environ.get("FLIGHT_FARE_ROOT", "")),
    Path.cwd(),
    Path(__file__).resolve().parents[3],
    Path("/home/nawaraj/Documents/assignment/sandhya_FFPPML/projects/Flight_Fare_Prediction"),
    Path("/home/nawaraj/Documents/assignment/sandhya_FFPPML/project_pp"),
]


def get_project_root() -> Path:
    """Find and return the root directory containing models/corrected_final_selected."""
    for candidate in _CANDIDATE_ROOTS:
        if candidate and candidate.exists():
            test_path = candidate / "models" / "corrected_final_selected"
            if test_path.is_dir():
                return candidate.resolve()
    # Fallback to current working directory or relative parent
    return Path(__file__).resolve().parents[3]


# Reference metrics from the authoritative holdout test evaluation:
# reports/corrected_v2/corrected_model_test_evaluation_report.md
MODEL_METADATA: Dict[str, Dict[str, Any]] = {
    "business": {
        "dataset": "business",
        "cabin_class": "Business",
        "split_strategy": "chronological",
        "feature_configuration": "baseline",
        "model_name": "Random Forest Regression",
        "model_file": "models/corrected_final_selected/business__chronological__baseline__random_forest_regression.joblib",
        "preprocessor_file": "data/processed/corrected_model_inputs/chronological/business/baseline/tree_unscaled/preprocessor.joblib",
        "test_rows": 9418,
        "features": 22,
        "mae": 3209.81,
        "rmse": 5038.35,
        "r2": 0.835926,
        "median_ae": 1964.25,
        "reference_start_date": "2022-02-11",
        "supported_airlines": ["Air India", "Vistara"],
    },
    "economy": {
        "dataset": "economy",
        "cabin_class": "Economy",
        "split_strategy": "chronological",
        "feature_configuration": "date_enhanced",
        "model_name": "Decision Tree Regression",
        "model_file": "models/corrected_final_selected/economy__chronological__date_enhanced__decision_tree_regression.joblib",
        "preprocessor_file": "data/processed/corrected_model_inputs/chronological/economy/date_enhanced/tree_unscaled/preprocessor.joblib",
        "test_rows": 21363,
        "features": 29,
        "mae": 756.807,
        "rmse": 1257.39,
        "r2": 0.577946,
        "median_ae": 459.672,
        "reference_start_date": "2022-02-11",
        "supported_airlines": [
            "Air India", "AirAsia", "GO FIRST", "Indigo",
            "SpiceJet", "StarAir", "Trujet", "Vistara",
        ],
    },
    "combined": {
        "dataset": "combined",
        "cabin_class": "Both",
        "split_strategy": "chronological",
        "feature_configuration": "date_enhanced",
        "model_name": "Random Forest Regression",
        "model_file": "models/corrected_final_selected/combined__chronological__date_enhanced__random_forest_regression.joblib",
        "preprocessor_file": "data/processed/corrected_model_inputs/chronological/combined/date_enhanced/tree_unscaled/preprocessor.joblib",
        "test_rows": 30781,
        "features": 31,
        "mae": 1532.55,
        "rmse": 3043.24,
        "r2": 0.98188,
        "median_ae": 737.324,
        "reference_start_date": "2022-02-11",
        "supported_airlines": [
            "Air India", "AirAsia", "GO FIRST", "Indigo",
            "SpiceJet", "StarAir", "Trujet", "Vistara",
        ],
    },
}


def normalize_model_key(key: str) -> str:
    """Normalize model key or cabin class name to canonical key ('business', 'economy', 'combined')."""
    if not isinstance(key, str):
        raise ValueError(f"Model key must be a string, got {type(key)}")
    normalized = key.strip().lower()
    if normalized in ("business", "business class"):
        return "business"
    if normalized in ("economy", "economy class"):
        return "economy"
    if normalized in ("combined", "all", "both"):
        return "combined"
    raise ValueError(f"Unknown cabin class or model identifier: '{key}'. Must be 'business', 'economy', or 'combined'.")


def get_model_metadata(cabin_or_model: str) -> Dict[str, Any]:
    """Return immutable metadata for the requested model."""
    key = normalize_model_key(cabin_or_model)
    return dict(MODEL_METADATA[key])


def _resolve_file_path(relative_path: str) -> Path:
    """Resolve a relative project path across candidate roots."""
    for candidate in _CANDIDATE_ROOTS:
        if candidate and candidate.exists():
            full_path = candidate / relative_path
            if full_path.exists():
                return full_path.resolve()
    # As a final check, look from current get_project_root()
    root = get_project_root()
    target = root / relative_path
    if target.exists():
        return target.resolve()
    raise FileNotFoundError(f"Could not locate required project file: '{relative_path}'. Checked candidates from root {root}")


@lru_cache(maxsize=4)
def load_model_and_preprocessor(cabin_or_model: str) -> Tuple[Any, Dict[str, Any]]:
    """
    Load and cache the trained regressor and preprocessor package.

    Returns:
        (estimator, preprocessor_dict)
    """
    key = normalize_model_key(cabin_or_model)
    meta = MODEL_METADATA[key]

    model_path = _resolve_file_path(meta["model_file"])
    preprocessor_path = _resolve_file_path(meta["preprocessor_file"])

    model = joblib.load(model_path)
    preprocessor_pkg = joblib.load(preprocessor_path)

    # Set regressor n_jobs to 1 to avoid multiprocessing overhead on interactive inferences
    if hasattr(model, "set_params"):
        try:
            model.set_params(n_jobs=1)
        except (ValueError, TypeError):
            pass

    return model, preprocessor_pkg
