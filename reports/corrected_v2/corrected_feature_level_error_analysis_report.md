# Corrected Feature-Level Test-Set Error Analysis

## Scope and method

- Analyses only the three validation-selected models evaluated on their corrected chronological test sets.
- Business: Random Forest Regression, baseline features.
- Economy: Decision Tree Regression, date-enhanced features.
- Combined: Random Forest Regression, date-enhanced features.
- Flight characteristics were attached from the matching corrected test split only after alignment checks passed.
- No model was retrained, no preprocessing was refitted, and no test data were used for model selection or tuning.
- Groups with fewer than 30 observations are flagged for cautious interpretation.

## Alignment verification

- Prediction configurations verified: 3 of 3
- Alignment checks passed: True
- Prediction rows across model files: 61,562
- The row total sums the three model-specific test files and is not a count of unique observations.
- Alignment was checked using row count, actual fare, travel date and cabin class. Where split_row_id was present, its sequence was also checked.

## Group-level interpretation

- MAE is the average absolute fare prediction error within a group.
- RMSE gives greater weight to larger errors.
- Mean residual is actual fare minus predicted fare. Positive values indicate underprediction; negative values indicate overprediction.
- Underprediction and overprediction rates exclude exact-zero residuals.
- Groups below 30 observations are flagged. Avoid strong conclusions from small groups.
- Route-level results are directional: for example, Delhi to Mumbai is distinct from Mumbai to Delhi.
- Group-level associations are descriptive and do not establish causal effects.
- Combined-model results should be interpreted alongside the separate Business and Economy results because fare scales differ substantially.

## Output files

- `reports/corrected_v2/tables/corrected_feature_level_error_metrics_all.csv`
- `reports/corrected_v2/tables/corrected_feature_level_alignment_verification.csv`
- `reports/corrected_v2/tables/corrected_feature_error_by_airline.csv`
- `reports/corrected_v2/tables/corrected_feature_error_by_route.csv`
- `reports/corrected_v2/tables/corrected_feature_error_by_stop_count.csv`
- `reports/corrected_v2/tables/corrected_feature_error_by_duration_group.csv`
- `reports/corrected_v2/tables/corrected_feature_error_by_cabin_class.csv`
- `reports/corrected_v2/tables/corrected_feature_error_by_travel_date.csv`

Enriched prediction files:

- `reports/corrected_v2/tables/corrected_enriched_test_predictions_business_baseline.csv`
- `reports/corrected_v2/tables/corrected_enriched_test_predictions_economy_date_enhanced.csv`
- `reports/corrected_v2/tables/corrected_enriched_test_predictions_combined_date_enhanced.csv`

Figures are saved under `reports/corrected_v2/figures`.

## Limitation

These results describe error patterns on the chronological holdout. They must not be used to select or tune models. Differences between groups may reflect correlated characteristics and the composition of the test observations.
