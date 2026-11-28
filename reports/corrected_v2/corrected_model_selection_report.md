# Corrected Model Selection Report

## Selection method

Models were selected using chronological validation only. For each dataset, six candidates were compared: three algorithms across baseline and date-enhanced feature configurations. The candidate with the lowest validation RMSE was selected.

The test sets were not loaded or used for model selection. Selections remain provisional until independent test evaluation.

## Selected candidates

| Dataset | Model | Features | MAE | RMSE | R² |
|---|---|---|---:|---:|---:|
| business | Random Forest Regression | baseline | 2335.636 | 3657.718 | 0.90972 |
| combined | Random Forest Regression | date_enhanced | 1295.322 | 2474.959 | 0.98813 |
| economy | Decision Tree Regression | date_enhanced | 660.972 | 1129.932 | 0.67763 |
