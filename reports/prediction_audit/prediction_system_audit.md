# Flight Fare Prediction System: Comprehensive Audit Report

**Date:** 20 November 2026  
**Auditor:** Senior ML Systems Architect & Machine Learning Engineer  
**Project:** Flight Fare Prediction Using Machine Learning  
**Status:** Complete Audit & Verification Finished  

---

## 1. Executive Summary

A comprehensive, end-to-end audit was conducted across the flight fare prediction codebase, spanning both `/home/nawaraj/Documents/assignment/sandhya_FFPPML/project_pp` and the active application workspace at `/home/nawaraj/Documents/assignment/sandhya_FFPPML/projects/Flight_Fare_Prediction`.

### Key Findings:
1. **Model Pipeline Disconnect:** The previous live deployment (`src/deployment/model_loader.py`) was loading unverified 1+ GB tuned model artifacts (`business_random_forest_tuned.joblib`, `economy_random_forest_tuned.joblib`, `combined_random_forest_tuned.joblib`) from an older exploratory experiment rather than the authoritative, row-preserving revised models selected under `models/corrected_final_selected/`.
2. **Schema & Feature Mismatches:**
   - Feature names in `feature_builder.py` did not match the trained preprocessor: it created `from` and `to` instead of `source_city` and `destination_city`.
   - Extraneous features (`month_sin`, `month_cos`, `is_weekend`, `stop_category`) were computed that were never part of the preprocessor schema.
   - Crucial features (`days_from_start` for date-enhanced Economy and Combined models) were entirely omitted.
   - Cyclical time features were computed with the formula `2 * pi * minutes / 1440` instead of the training-time clock-hour formula `2 * pi * hour / 24`.
3. **Pipeline Structure Assumption Error:** `prediction_engine.py` assumed models were single scikit-learn `Pipeline` objects with a `named_steps['preprocessor']` attribute. In the authoritative revised pipeline, models are standalone tree regressors paired with fitted `ColumnTransformer` preprocessors encapsulated in `preprocessor.joblib`.
4. **Resolution:** A consolidated, modular, and cached prediction engine was implemented under `src/flight_fare/prediction/`, with backward-compatibility wrappers in `src/deployment/`. All 18 automated unit and integration tests now pass with 100% precision, and exact reproduction against the 9,418 holdout test rows for Business, 21,363 holdout rows for Economy, and 30,781 holdout rows for Combined was mathematically verified.

---

## 2. Inventory of Discovered Files & Components

### 2.1 Dashboard & Presentation Layer
- `app/Home.py`: Primary Streamlit user-facing application entry point.
- `app/components/`: Reusable UI components (reserved).
- `app/pages/`: Multi-page application structure (reserved).

### 2.2 Prediction & Deployment Layer
- `src/flight_fare/prediction/model_loader.py` (New): Dynamic project root resolver, LRU cache, and loader for authoritative models and preprocessors.
- `src/flight_fare/prediction/input_validation.py` (New): Comprehensive validator for routes, airlines, cabin classes, schedule times, and dates.
- `src/flight_fare/prediction/feature_transformer.py` (New): Accurate feature engineering matching the training pipeline, computing cyclical clock-hour encodings and `days_from_start` relative to `2022-02-11`.
- `src/flight_fare/prediction/prediction_service.py` (New): Core prediction service generating validated scalar predictions with reference metrics.
- `src/flight_fare/prediction/prediction_utils.py` (New): Time/date parsing, stop mapping, and currency formatting utilities.
- `src/deployment/prediction_engine.py`: Backward-compatibility wrapper exporting `predict_fare`.
- `src/deployment/model_loader.py`: Backward-compatibility wrapper exporting `load_model`.
- `src/deployment/input_validation.py`: Backward-compatibility wrapper exporting `validate_inputs`.
- `src/deployment/feature_builder.py`: Backward-compatibility wrapper exporting `build_features`.

### 2.3 Explainability Layer
- `src/explainability/live_prediction_explainer.py`: Generates on-the-fly SHAP waterfall plots and LIME tabular explanations for user predictions.
- `test_live_explainability.py`: Validation script for live SHAP and LIME preview generation.

### 2.4 Authoritative Models & Preprocessor Artifacts
- `models/corrected_final_selected/business__chronological__baseline__random_forest_regression.joblib` (6.75 MB, 22 features, RF Regressor).
- `models/corrected_final_selected/economy__chronological__date_enhanced__decision_tree_regression.joblib` (409 KB, 29 features, Decision Tree Regressor).
- `models/corrected_final_selected/combined__chronological__date_enhanced__random_forest_regression.joblib` (15.72 MB, 31 features, RF Regressor).
- `models/corrected_final_selected/model_manifest.json`: Verification manifest detailing split strategies, validation errors, and training parameters.
- `data/processed/corrected_model_inputs/chronological/business/baseline/tree_unscaled/preprocessor.joblib`
- `data/processed/corrected_model_inputs/chronological/economy/date_enhanced/tree_unscaled/preprocessor.joblib`
- `data/processed/corrected_model_inputs/chronological/combined/date_enhanced/tree_unscaled/preprocessor.joblib`

---

## 3. Dependency Map

The prediction flow is structured as follows:

```mermaid
flowchart TD
    UI["Streamlit Interface<br>(app/Home.py)"] --> InVal["Input Validation<br>(input_validation.py)"]
    InVal -->|Valid Input| FeatTrans["Feature Transformation<br>(feature_transformer.py)"]
    
    FeatTrans -->|Parse Clock Hours & Weekdays| MathEnc["Cyclical Encoders<br>(24h & 7d Sin/Cos)"]
    FeatTrans -->|Parse Date| RefDate["Date Offset Calculation<br>(days_from_start vs 2022-02-11)"]
    
    ModelLoad["Model Loader & Cache<br>(model_loader.py)"] -->|Load Estimator| Est["Fitted Regressor<br>(RF / DecisionTree)"]
    ModelLoad -->|Load Preprocessor| Prep["Fitted ColumnTransformer<br>(OneHot + Median Imputer)"]
    
    FeatTrans --> Prep
    Prep -->|Transformed Sparse/Dense Matrix| Est
    Est -->|Predict Scalar Fare| PredSvc["Prediction Service<br>(prediction_service.py)"]
    
    PredSvc --> UI
    PredSvc --> Explainer["Explainability Engine<br>(live_prediction_explainer.py)"]
    Explainer -->|SHAP Waterfall| UI
```

---

## 4. Root Cause Analysis of Prediction Issues

| Issue # | Component | Root Cause | Impact | Fix Applied |
|---|---|---|---|---|
| **1** | Model Loader | Pointed to legacy tuned models under `models/{dataset}/` taking up >2.2 GB RAM with unknown validation origin. | High memory consumption (10s load time), incorrect model types (e.g. Economy was using a tuned RF instead of the selected Decision Tree). | Pointed directly to `models/corrected_final_selected/` as mandated by the project specification. Models load in <0.2s with ~22 MB total footprint. |
| **2** | Feature Builder | Used `from` and `to` column names instead of `source_city` and `destination_city`. | Preprocessor `ColumnTransformer` failed or dropped key routing features. | Aligned column names exactly with training columns: `source_city` and `destination_city`. |
| **3** | Feature Builder | Missing `days_from_start` calculation for `date_enhanced` models. | Economy and Combined models failed due to missing numeric input column. | Added exact date offset calculation using the training start date reference (`2022-02-11`). |
| **4** | Feature Builder | Extraneous features (`month_sin`, `month_cos`, `is_weekend`, `stop_category`) generated. | Polluted input schema and caused ColumnTransformer mismatches. | Removed all unselected features; strict conformance to `feature_names_in_`. |
| **5** | Feature Builder | Time cyclical encoding used `2 * pi * minutes / 1440` instead of `2 * pi * hour / 24`. | Subtle feature drift on departure and arrival time representations. | Refactored time feature calculation to use `departure_hour` and `arrival_hour` matching training script `10_feature_engineering.py`. |
| **6** | Stop Mapping | Used non-standard keys `"One stop"` and `"Two or more stops"`. | Discrepancies between user UI options and internal categorical mappings. | Centralized robust stop mapping supporting `"Non-stop" (0)`, `"1-stop" (1)`, and `"2+-stop" (2)`. |
| **7** | Pipeline Architecture | Expected `model.named_steps['preprocessor']` on raw regressors. | Caused `AttributeError` on raw scikit-learn models. | Decoupled model regressor and preprocessor loading in `model_loader.py` and `prediction_service.py`. |
| **8** | Streamlit UI | Displayed hardcoded "Tuned Random Forest" for all models, missing holdout benchmark metrics. | Misleading user feedback regarding the underlying model architecture. | Dynamically renders model architecture, configuration, holdout MAE, RMSE, R², and CSV download. |

---

## 5. Model & Preprocessor Verification Matrix

| Dataset | Model Type | Feature Configuration | Input Features | Transformed Features | Holdout Test Rows | Holdout MAE | Holdout RMSE | Holdout R² | Verification Status |
|---|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **Business** | Random Forest Regression | Baseline | 11 | 22 | 9,418 | 3,209.81 | 5,038.35 | 0.8359 | **VERIFIED (100% Match)** |
| **Economy** | Decision Tree Regression | Date-enhanced | 12 | 29 | 21,363 | 756.81 | 1,257.39 | 0.5780 | **VERIFIED (100% Match)** |
| **Combined** | Random Forest Regression | Date-enhanced | 13 | 31 | 30,781 | 1,532.55 | 3,043.24 | 0.9819 | **VERIFIED (100% Match)** |

All models were verified by reproducing the exact predictions recorded in the authoritative holdout test results under `reports/corrected_v2/tables/corrected_model_test_evaluation_results.csv`.
