# Flight Fare Prediction: Model Validation Results

## Experiment design

- Completed experiments: 36
- Algorithms: Linear Regression, Decision Tree Regression, Random Forest Regression
- Datasets: Business, Economy, Combined
- Split strategies: random and chronological
- Feature configurations: baseline and date-enhanced
- Primary comparison metric: validation RMSE
- Additional metrics: MAE and R²
- Test data: not used in this stage

## Best validation model in each experiment group

| Dataset | Split | Features | Model | MAE | RMSE | R² |
|---|---|---|---|---:|---:|---:|
| business | chronological | baseline | Random Forest Regression | 2335.64 | 3657.72 | 0.9097 |
| business | chronological | date_enhanced | Random Forest Regression | 2248.36 | 3902.50 | 0.8972 |
| business | random | baseline | Random Forest Regression | 2821.44 | 4834.08 | 0.8631 |
| business | random | date_enhanced | Random Forest Regression | 2673.98 | 4585.26 | 0.8769 |
| combined | chronological | baseline | Random Forest Regression | 2266.64 | 2993.73 | 0.9826 |
| combined | chronological | date_enhanced | Random Forest Regression | 1295.32 | 2474.96 | 0.9881 |
| combined | random | baseline | Random Forest Regression | 2454.10 | 3808.82 | 0.9717 |
| combined | random | date_enhanced | Random Forest Regression | 1551.41 | 3035.97 | 0.9820 |
| economy | chronological | baseline | Random Forest Regression | 2148.15 | 2512.47 | -0.5939 |
| economy | chronological | date_enhanced | Decision Tree Regression | 660.97 | 1129.93 | 0.6776 |
| economy | random | baseline | Random Forest Regression | 2162.97 | 2991.33 | 0.3502 |
| economy | random | date_enhanced | Random Forest Regression | 878.56 | 1530.67 | 0.8299 |

## Interpretation guidance

Lower MAE and RMSE indicate smaller prediction errors. Higher R² indicates that the model explains a larger proportion of the variation in the validation target. Compare models within the same dataset, split strategy and feature configuration.

Do not use these validation results as final test performance. Select the model configuration using validation results, then evaluate the selected configuration once on the untouched test split in a separate evaluation step.

## Output files

- `reports/corrected_v2/tables/model_validation_results.csv`
- `reports/corrected_v2/tables/model_validation_results_ranked.csv`
- `reports/corrected_v2/tables/model_training_summary.json`
