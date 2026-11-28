# Corrected Feature-Importance Analysis

## Scope and selected models

The analysis uses only the three models selected through the corrected chronological validation workflow:

| Dataset | Selected model | Feature configuration |
|---|---|---|
| Business | Random Forest Regression | Baseline |
| Economy | Decision Tree Regression | Date-enhanced |
| Combined | Random Forest Regression | Date-enhanced |

No models were retrained, no preprocessing transformers were refitted, and no model-selection decisions were made using these results.

## Method

Tree impurity importance was extracted from each fitted selected estimator. One-hot encoded columns were grouped under their original engineered feature by summing their impurity values.

Grouped permutation importance was calculated on the corresponding chronological test set using 10 repeats per original feature (random seed 42). All transformed columns belonging to an original feature were permuted together using the same row permutation. Importance is reported as the increase in MAE and RMSE and the decrease in R² relative to baseline predictions.

The test set is used here for post-selection model interpretation only. These results must not be used to revise model selection or tune hyperparameters.

## Baseline test performance

| Dataset | Model | Test rows | MAE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| Business | Random Forest Regression | 9,418 | 3209.81 | 5038.35 | 0.8359 |
| Economy | Decision Tree Regression | 21,363 | 756.81 | 1257.39 | 0.5779 |
| Combined | Random Forest Regression | 30,781 | 1532.55 | 3043.24 | 0.9819 |

## Business feature-importance results

| Rank | Feature | Mean RMSE increase | Mean MAE increase | R² decrease | Impurity rank |
|---:|---|---:|---:|---:|---:|
| 1 | duration_minutes | 7122.331 | 4537.830 | 0.79177 | 1 |
| 2 | airline | 4803.541 | 3413.219 | 0.46202 | 4 |
| 3 | destination_city | 4386.153 | 3706.328 | 0.41004 | 3 |
| 4 | source_city | 4236.604 | 3645.316 | 0.39197 | 2 |
| 5 | arrival_hour_sin | 1084.507 | 906.192 | 0.07824 | 8 |
| 6 | departure_hour_sin | 1002.776 | 864.720 | 0.07181 | 7 |
| 7 | arrival_hour_cos | 936.656 | 778.256 | 0.06668 | 9 |
| 8 | departure_hour_cos | 913.424 | 778.550 | 0.06489 | 6 |
| 9 | stop_count | 481.809 | 376.418 | 0.03289 | 5 |
| 10 | weekday_cos | 4.196 | 15.514 | 0.00027 | 11 |

## Economy feature-importance results

| Rank | Feature | Mean RMSE increase | Mean MAE increase | R² decrease | Impurity rank |
|---:|---|---:|---:|---:|---:|
| 1 | airline | 965.221 | 785.248 | 0.89672 | 3 |
| 2 | duration_minutes | 733.669 | 555.794 | 0.63629 | 2 |
| 3 | source_city | 396.318 | 364.471 | 0.30802 | 4 |
| 4 | destination_city | 334.476 | 327.901 | 0.25443 | 5 |
| 5 | departure_hour_cos | 286.340 | 128.629 | 0.21416 | 7 |
| 6 | arrival_hour_sin | 235.838 | 149.011 | 0.17322 | 8 |
| 7 | stop_count | 179.222 | 110.882 | 0.12891 | 6 |
| 8 | arrival_hour_cos | 141.862 | 88.989 | 0.10061 | 10 |
| 9 | departure_hour_sin | 88.461 | 60.814 | 0.06148 | 9 |
| 10 | weekday_sin | 11.843 | 7.604 | 0.00799 | 11 |

## Combined feature-importance results

| Rank | Feature | Mean RMSE increase | Mean MAE increase | R² decrease | Impurity rank |
|---:|---|---:|---:|---:|---:|
| 1 | cabin_class | 27295.896 | 18253.963 | 1.78286 | 1 |
| 2 | duration_minutes | 4152.575 | 1855.318 | 0.08320 | 2 |
| 3 | airline | 2208.939 | 1337.465 | 0.03585 | 3 |
| 4 | destination_city | 2095.883 | 1193.315 | 0.03355 | 6 |
| 5 | source_city | 2022.650 | 1201.610 | 0.03209 | 5 |
| 6 | stop_count | 573.601 | 351.117 | 0.00748 | 7 |
| 7 | arrival_hour_sin | 501.640 | 294.844 | 0.00647 | 9 |
| 8 | arrival_hour_cos | 466.150 | 243.094 | 0.00598 | 11 |
| 9 | departure_hour_cos | 407.707 | 252.519 | 0.00518 | 8 |
| 10 | departure_hour_sin | 407.304 | 228.427 | 0.00518 | 10 |

## Interpretation cautions

- Permutation importance measures predictive reliance under this test-set permutation procedure. It does not establish causality.
- Larger positive MAE/RMSE increases and R² decreases indicate greater dependence on that feature for the evaluated model and test set.
- Negative permutation values can occur when a shuffled feature happens to improve test performance; they do not prove that the feature is harmful.
- Correlated predictors can substitute for one another and reduce the apparent importance of individual features.
- Tree impurity importance and permutation importance use different scales and should not be compared numerically. Their ranks may also differ because they measure different properties.
- Combined-model importance should be interpreted alongside the separate Business and Economy results because the combined target contains two distinct fare distributions.
- The Economy and Combined date-enhanced models include days_from_start. Its importance reflects temporal association within the observed data period, not a causal effect or a guarantee of future performance.

## Output files

- `reports/corrected_v2/tables/corrected_tree_impurity_importance.csv`
- `reports/corrected_v2/tables/corrected_tree_impurity_transformed_columns.csv`
- `reports/corrected_v2/tables/corrected_permutation_feature_importance.csv`
- `reports/corrected_v2/tables/corrected_feature_importance_comparison.csv`
- `reports/corrected_v2/tables/corrected_feature_importance_summary.json`
- `reports/corrected_v2/corrected_feature_importance_report.md`
- Figures: `reports/corrected_v2/figures`
