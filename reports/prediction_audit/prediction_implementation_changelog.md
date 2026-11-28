# Flight Fare Prediction Implementation Change Log

**Date:** 20 November 2026  
**Project:** Flight Fare Prediction Using Machine Learning  
**Scope:** Reusable Prediction Engine, Model Verification, and Streamlit Dashboard Improvement  

---

## 1. Summary of Actions Taken

In accordance with strict project rules:
- No raw CSV datasets were modified or overwritten.
- No models were retrained; the authoritative models from `models/corrected_final_selected/` and preprocessors from `data/processed/corrected_model_inputs/` were loaded as-is.
- No preprocessor was refitted.
- Existing source files were backed up with `.bak` extensions before modification.
- All 18 automated tests across `tests/prediction/` and `tests/` pass with zero failures.

---

## 2. Inventory of File Changes

### 2.1 Files Created

| Path | Purpose / Description |
|---|---|
| `src/flight_fare/__init__.py` | Package root initialization for the clean `flight_fare` namespace. |
| `src/flight_fare/prediction/__init__.py` | Public API export for the prediction engine (`predict_fare`, validators, metadata, utils). |
| `src/flight_fare/prediction/model_loader.py` | Centralized model and preprocessor loader with dynamic project root discovery and `@lru_cache`. |
| `src/flight_fare/prediction/input_validation.py` | Strict validation for cities, airlines, schedule times, durations, dates, and cabin classes. |
| `src/flight_fare/prediction/feature_transformer.py` | Faithful training-time feature reconstruction, cyclical encodings, and `days_from_start` offset. |
| `src/flight_fare/prediction/prediction_service.py` | End-to-end inference service ensuring finite scalar output, warnings, and structured outputs. |
| `src/flight_fare/prediction/prediction_utils.py` | Robust time and date parsers, stop mapping, and currency formatting utilities. |
| `tests/prediction/__init__.py` | Package initialization for prediction automated test suite. |
| `tests/prediction/test_prediction_engine.py` | 14 comprehensive unit and integration test cases for inference, validation, and holdout replication. |
| `reports/prediction_audit/prediction_system_audit.md` | Full discovery, dependency mapping, root-cause diagnosis, and verification report. |
| `reports/prediction_audit/prediction_implementation_changelog.md` | Exhaustive record of modified, created, and deprecated files with architectural rationale. |

### 2.2 Files Modified

| Path | Backup Location | Description of Modifications |
|---|---|---|
| `app/Home.py` | `app/Home.py.bak` | - Switched imports to the revised prediction engine (`src.flight_fare.prediction`).<br>- Updated model architecture display in sidebar to reflect actual models (Baseline RF for Business, Date-Enhanced DT for Economy).<br>- Added holdout benchmark metrics (MAE, RMSE, R²) in the sidebar and results expander.<br>- Form validation for same-city routing and positive duration.<br>- Added CSV download buttons for single predictions and prediction history.<br>- Retained existing UI styles, hero banner, metrics cards, and SHAP waterfall visualizations. |
| `src/deployment/model_loader.py` | `src/deployment/model_loader.py.bak` | Converted into a clean backward-compatibility adapter delegating to `src.flight_fare.prediction.model_loader`. |
| `src/deployment/prediction_engine.py` | `src/deployment/prediction_engine.py.bak` | Converted into a backward-compatibility adapter delegating to `src.flight_fare.prediction.prediction_service`. |
| `src/deployment/input_validation.py` | `src/deployment/input_validation.py.bak` | Converted into a backward-compatibility adapter delegating to `src.flight_fare.prediction.input_validation`. |
| `src/deployment/feature_builder.py` | `src/deployment/feature_builder.py.bak` | Converted into a backward-compatibility adapter delegating to `src.flight_fare.prediction.feature_transformer`. |
| `src/explainability/live_prediction_explainer.py` | `src/explainability/live_prediction_explainer.py.bak` | - Decoupled regressor and preprocessor loading from the assumed Pipeline structure.<br>- Aligned feature label mappings with the authoritative preprocessor output names (`numeric__duration_minutes`, `categorical__source_city_<city>`, etc.).<br>- Fixed LIME context loading to look up `onehot` step instead of nonexistent `encoder` step.<br>- Verified live SHAP waterfall plot and LIME attribution generation. |
| `pyproject.toml` | N/A | Added `pythonpath = ["."]` under `[tool.pytest.ini_options]` so pytest automatically resolves package imports. |

### 2.3 Files Deprecated / Replaced

| Path | Status | Reason |
|---|---|---|
| `models/business/business_random_forest_tuned.joblib` (249 MB) | Deprecated | Superseded by authoritative model: `models/corrected_final_selected/business__chronological__baseline__random_forest_regression.joblib` (6.75 MB). Retained on disk without deletion per Rule 5. |
| `models/economy/economy_random_forest_tuned.joblib` (883 MB) | Deprecated | Superseded by authoritative model: `models/corrected_final_selected/economy__chronological__date_enhanced__decision_tree_regression.joblib` (409 KB). Retained on disk without deletion per Rule 5. |
| `models/combined/combined_random_forest_tuned.joblib` (1.13 GB) | Deprecated | Superseded by authoritative model: `models/corrected_final_selected/combined__chronological__date_enhanced__random_forest_regression.joblib` (15.72 MB). Retained on disk without deletion per Rule 5. |

---

## 3. Verification & Compliance Checklist

- [x] Rule 1: Raw CSV files intact and unmodified.
- [x] Rule 2: No models were retrained.
- [x] Rule 3: No preprocessors were refitted.
- [x] Rule 4: No mixing of older pipelines; revised row-preserving pipeline is exclusively used.
- [x] Rule 5: No existing models, reports, datasets, or scripts deleted.
- [x] Rule 6: Unrelated EDA and evaluation workflows unchanged.
- [x] Rule 7: Prediction outputs computed purely from live model inference without hardcoding.
- [x] Rule 8: Validation errors strictly reported; no silent substitutions.
- [x] Rule 9: Source files backed up before modification (`.bak`).
- [x] Rule 10: Clear implementation record documented in this changelog.
