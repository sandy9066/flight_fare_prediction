# Corrected Chronological Holdout Test Evaluation

## Evaluation protocol

- One model per dataset was selected using corrected validation results.
- Only the chronological holdout test split was evaluated.
- Saved models and transformed test matrices were loaded as-is.
- No model or preprocessor was refitted.
- Test results were not used to select or tune models.

## Preselected models

- **Business:** Random Forest Regression (baseline)
- **Economy:** Decision Tree Regression (date_enhanced)
- **Combined:** Random Forest Regression (date_enhanced)

## Test results

| Dataset   | Split_Strategy   | Feature_Configuration   | Model                    |   Test_Rows |   Features |      MAE |    RMSE |       R2 |   Median_Absolute_Error | Model_File                                                                                              | Test_Input_Directory                                                                     | Status    |
|:----------|:-----------------|:------------------------|:-------------------------|------------:|-----------:|---------:|--------:|---------:|------------------------:|:--------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------|:----------|
| business  | chronological    | baseline                | Random Forest Regression |        9418 |         22 | 3209.81  | 5038.35 | 0.835926 |                1964.25  | models/corrected_final_selected/business__chronological__baseline__random_forest_regression.joblib      | data/processed/corrected_model_inputs/chronological/business/baseline/tree_unscaled      | COMPLETED |
| combined  | chronological    | date_enhanced           | Random Forest Regression |       30781 |         31 | 1532.55  | 3043.24 | 0.98188  |                 737.324 | models/corrected_final_selected/combined__chronological__date_enhanced__random_forest_regression.joblib | data/processed/corrected_model_inputs/chronological/combined/date_enhanced/tree_unscaled | COMPLETED |
| economy   | chronological    | date_enhanced           | Decision Tree Regression |       21363 |         29 |  756.807 | 1257.39 | 0.577946 |                 459.672 | models/corrected_final_selected/economy__chronological__date_enhanced__decision_tree_regression.joblib  | data/processed/corrected_model_inputs/chronological/economy/date_enhanced/tree_unscaled  | COMPLETED |

## Combined dataset performance by cabin class

| Dataset   | Feature_Configuration   | Model                    | Cabin_Class   |   Test_Rows |      MAE |    RMSE |       R2 |   Median_Absolute_Error |
|:----------|:------------------------|:-------------------------|:--------------|------------:|---------:|--------:|---------:|------------------------:|
| combined  | date_enhanced           | Random Forest Regression | Business      |        9418 | 3215.41  | 5225.31 | 0.823523 |                1705.01  |
| combined  | date_enhanced           | Random Forest Regression | Economy       |       21363 |  790.647 | 1143.3  | 0.651058 |                 577.812 |

## Run summary

- Completed: 3 / 3
- Failed: 0

These are final holdout test results. They must not be used to tune hyperparameters, choose a different model, or revise feature configurations. Any such changes would require a new untouched test set.
