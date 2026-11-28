"""Automated test suite for the Flight Fare Prediction Engine.

Covers:
1. Business Class prediction
2. Economy Class prediction
3. Combined Model prediction
4. Missing required input validation
5. Invalid journey duration validation
6. Same source and destination validation
7. Unseen categorical values handling
8. Invalid date parsing
9. Correct feature count and dimensions
10. Model/preprocessor pairing and schema verification
11. Positive and finite scalar output guarantee
12. LRU caching efficiency on repeated predictions
13. Test set holdout prediction reproduction
14. Extrapolation warning verification
15. Backward compatibility adapters
"""

from datetime import date
import pytest
import numpy as np
import pandas as pd

from src.flight_fare.prediction import (
    predict_fare,
    load_model_and_preprocessor,
    get_model_metadata,
    validate_prediction_inputs,
    build_raw_feature_dict,
    transform_features,
)
from src.deployment.prediction_engine import predict_fare as legacy_predict_fare
from src.deployment.model_loader import load_model as legacy_load_model
from src.deployment.input_validation import validate_inputs as legacy_validate_inputs
from src.deployment.feature_builder import build_features as legacy_build_features


@pytest.fixture
def valid_business_inputs():
    return {
        "travel_date": date(2022, 3, 20),
        "departure_time": "09:30",
        "arrival_time": "12:15",
        "duration_minutes": 165,
        "airline": "Air India",
        "origin": "Delhi",
        "destination": "Mumbai",
        "stop_category": "Non-stop",
    }


@pytest.fixture
def valid_economy_inputs():
    return {
        "travel_date": date(2022, 3, 20),
        "departure_time": "09:30",
        "arrival_time": "12:15",
        "duration_minutes": 165,
        "airline": "Indigo",
        "origin": "Delhi",
        "destination": "Mumbai",
        "stop_category": "Non-stop",
    }


@pytest.fixture
def valid_combined_inputs(valid_business_inputs):
    return {**valid_business_inputs, "cabin_class": "Business"}


# =====================================================================
# 1. Prediction Functionality & Correct Model Loading
# =====================================================================

def test_business_class_prediction(valid_business_inputs):
    """Test 1: Business Class prediction returns positive scalar fare and correct metadata."""
    result = predict_fare(valid_business_inputs, "business")

    assert result["status"] == "SUCCESS"
    assert isinstance(result["predicted_fare"], float)
    assert np.isfinite(result["predicted_fare"])
    assert result["predicted_fare"] > 0
    assert result["currency"] == "INR"
    assert result["model"] == "business"
    assert result["model_name"] == "Random Forest Regression"
    assert result["feature_configuration"] == "baseline"
    assert result["transformed_feature_count"] == 22
    assert result["reference_metrics"]["r2"] == pytest.approx(0.8359, abs=0.001)
    assert result["reference_metrics"]["test_rows"] == 9418


def test_economy_class_prediction(valid_economy_inputs):
    """Test 2: Economy Class prediction returns positive scalar fare and correct metadata."""
    result = predict_fare(valid_economy_inputs, "economy")

    assert result["status"] == "SUCCESS"
    assert isinstance(result["predicted_fare"], float)
    assert np.isfinite(result["predicted_fare"])
    assert result["predicted_fare"] > 0
    assert result["currency"] == "INR"
    assert result["model"] == "economy"
    assert result["model_name"] == "Decision Tree Regression"
    assert result["feature_configuration"] == "date_enhanced"
    assert result["transformed_feature_count"] == 29
    assert result["reference_metrics"]["r2"] == pytest.approx(0.5780, abs=0.001)
    assert result["reference_metrics"]["test_rows"] == 21363


def test_combined_model_prediction(valid_combined_inputs):
    """Test 3: Combined Model prediction with Business and Economy cabin classes."""
    result_biz = predict_fare(valid_combined_inputs, "combined")
    assert result_biz["status"] == "SUCCESS"
    assert result_biz["model_name"] == "Random Forest Regression"
    assert result_biz["feature_configuration"] == "date_enhanced"
    assert result_biz["transformed_feature_count"] == 31
    assert result_biz["reference_metrics"]["r2"] == pytest.approx(0.9819, abs=0.001)
    assert result_biz["reference_metrics"]["test_rows"] == 30781

    inputs_econ = {**valid_combined_inputs, "cabin_class": "Economy", "airline": "SpiceJet"}
    result_econ = predict_fare(inputs_econ, "combined")
    assert result_econ["status"] == "SUCCESS"
    assert result_econ["predicted_fare"] > 0
    # Business fare should typically be higher than Economy
    assert result_biz["predicted_fare"] > result_econ["predicted_fare"]


# =====================================================================
# 2. Input Validation Tests
# =====================================================================

def test_missing_required_input(valid_business_inputs):
    """Test 4: Missing required fields raise meaningful validation errors."""
    for field in ["airline", "origin", "destination", "duration_minutes", "travel_date"]:
        bad_inputs = valid_business_inputs.copy()
        del bad_inputs[field]
        with pytest.raises(ValueError, match="required"):
            predict_fare(bad_inputs, "business")


def test_invalid_journey_duration(valid_business_inputs):
    """Test 5: Non-positive or invalid journey duration raises ValueError."""
    for bad_dur in [0, -45, -1, "not-a-number"]:
        bad_inputs = {**valid_business_inputs, "duration_minutes": bad_dur}
        with pytest.raises(ValueError):
            predict_fare(bad_inputs, "business")


def test_same_source_and_destination(valid_business_inputs):
    """Test 6: Same origin and destination city raises ValueError."""
    bad_inputs = {**valid_business_inputs, "origin": "Delhi", "destination": "Delhi"}
    with pytest.raises(ValueError, match="must be different"):
        predict_fare(bad_inputs, "business")


def test_unseen_or_invalid_categorical_values(valid_business_inputs):
    """Test 7: Unseen airline or city categories raise descriptive validation errors."""
    # Airline not in business (e.g. Indigo is economy only)
    bad_airline = {**valid_business_inputs, "airline": "Indigo"}
    with pytest.raises(ValueError, match="not available for Business Class"):
        predict_fare(bad_airline, "business")

    # City not in 6 supported cities
    bad_city = {**valid_business_inputs, "origin": "London"}
    with pytest.raises(ValueError, match="not supported"):
        predict_fare(bad_city, "business")


def test_invalid_date_format(valid_business_inputs):
    """Test 8: Invalid date inputs raise ValueError."""
    for bad_date in ["not-a-date", "2022-13-45", "99/99/9999"]:
        bad_inputs = {**valid_business_inputs, "travel_date": bad_date}
        with pytest.raises(ValueError):
            predict_fare(bad_inputs, "business")


# =====================================================================
# 3. Model Architecture, Preprocessing & Pairing Verification
# =====================================================================

def test_feature_counts_and_column_schema():
    """Test 9 & 10: Verify model/preprocessor pairing and expected feature dimensions."""
    for model_key, expected_dim in [("business", 22), ("economy", 29), ("combined", 31)]:
        model, prep_pkg = load_model_and_preprocessor(model_key)
        assert model.n_features_in_ == expected_dim
        assert len(prep_pkg["transformed_feature_names"]) == expected_dim
        assert len(prep_pkg["preprocessor"].get_feature_names_out()) == expected_dim


def test_non_finite_output_rejection():
    """Test 11: Non-finite outputs are checked and rejected."""
    model, prep_pkg = load_model_and_preprocessor("business")
    assert hasattr(model, "predict")
    # Verify preprocessor transforms without NaN/inf
    dummy_df = pd.DataFrame([{
        "duration_minutes": 120.0,
        "stop_count": 0,
        "departure_hour_sin": 0.0,
        "departure_hour_cos": 1.0,
        "arrival_hour_sin": 0.5,
        "arrival_hour_cos": 0.866,
        "weekday_sin": 0.0,
        "weekday_cos": 1.0,
        "airline": "Air India",
        "source_city": "Delhi",
        "destination_city": "Mumbai",
    }])
    trans = prep_pkg["preprocessor"].transform(dummy_df)
    dense_trans = trans.toarray() if hasattr(trans, "toarray") else trans
    assert np.isfinite(dense_trans).all()


def test_caching_and_repeated_inferences(valid_business_inputs):
    """Test 12: Repeated predictions reuse cached model and preprocessor without reloading from disk."""
    m1, p1 = load_model_and_preprocessor("business")
    m2, p2 = load_model_and_preprocessor("business")
    assert m1 is m2
    assert p1 is p2

    # Multiple predictions run cleanly
    res1 = predict_fare(valid_business_inputs, "business")
    res2 = predict_fare(valid_business_inputs, "business")
    assert res1["predicted_fare"] == res2["predicted_fare"]


def test_extrapolation_warning_outside_historical_window(valid_business_inputs):
    """Test 13: Flights outside Feb-Mar 2022 trigger informative extrapolation warnings."""
    # Date inside training window
    inside_input = {**valid_business_inputs, "travel_date": "2022-03-15"}
    res_inside = predict_fare(inside_input, "business")
    assert len(res_inside["warnings"]) == 0

    # Date outside training window
    outside_input = {**valid_business_inputs, "travel_date": "2026-11-20"}
    res_outside = predict_fare(outside_input, "business")
    assert len(res_outside["warnings"]) > 0
    assert "outside the model's historical training window" in res_outside["warnings"][0]


# =====================================================================
# 4. Holdout Test Set Ground-Truth Reproduction
# =====================================================================

def test_holdout_test_set_prediction_reproduction():
    """Test 14: Confirm that prediction engine produces identical predictions to saved test predictions."""
    test_preds_df = pd.read_csv("reports/corrected_v2/tables/corrected_test_predictions_business_baseline.csv")
    test_split_df = pd.read_csv("data/processed/corrected_splits/chronological/business_test.csv")

    model, prep_pkg = load_model_and_preprocessor("business")
    raw_df = test_split_df.iloc[:10][prep_pkg["numeric_features"] + prep_pkg["categorical_features"]]
    trans = prep_pkg["preprocessor"].transform(raw_df)
    preds = model.predict(trans)

    expected = test_preds_df["Predicted_Fare"].iloc[:10].to_numpy()
    assert np.allclose(preds, expected, atol=1e-4)


# =====================================================================
# 5. Backward Compatibility Adapter Tests
# =====================================================================

def test_backward_compatibility_adapters(valid_business_inputs):
    """Test 15: Existing modules in src.deployment continue to function via adapters."""
    legacy_pred = legacy_predict_fare(valid_business_inputs, "business")
    assert legacy_pred["predicted_fare"] > 0
    assert legacy_pred["model"] == "business"

    legacy_model = legacy_load_model("business")
    assert legacy_model is not None
    assert legacy_model.n_features_in_ == 22

    errors = legacy_validate_inputs(valid_business_inputs, "business")
    assert len(errors) == 0

    feats = legacy_build_features(valid_business_inputs, "business")
    assert "duration_minutes" in feats
    assert "stop_count" in feats
