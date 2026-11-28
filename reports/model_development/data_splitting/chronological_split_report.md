# Chronological Data Splitting Report

## 1. Objective

The engineered flight-fare datasets were divided into
training, validation and testing partitions to evaluate
model performance on later travel dates.

## 2. Splitting approach

A chronological 70/15/15 split was applied based on
unique travel dates.

Entire calendar dates were assigned to one partition.
This prevents observations from the same travel date
appearing across different partitions.

## 3. Date coverage

Total unique travel dates: 49

| Partition | Dates | Start | End |
|---|---:|---|---|
| Training | 34 | 2022-02-11 | 2022-03-16 |
| Validation | 7 | 2022-03-17 | 2022-03-23 |
| Testing | 8 | 2022-03-24 | 2022-03-31 |

The percentages are approximate at the row level because
complete travel dates were kept together.

## 4. Dataset outputs

Each Business, Economy and Combined dataset was divided
using the same calendar boundaries.

The original columns and target variable were retained.
No imputation, scaling, encoding or feature selection
was performed during this stage.

## 5. Leakage prevention

- The test partition contains the latest travel dates.
- Test observations were not used for feature selection,
  hyperparameter tuning or model selection.
- All future preprocessing transformations must be fitted
  using training data only.
- The validation partition will be used for model comparison
  and hyperparameter selection.

## 6. Limitations

The source data covers a limited travel period.
Chronological testing therefore measures performance
on later dates within this dataset, not necessarily on
other seasons or current market conditions.

## 7. Next stage

Model preprocessing, feature selection and regression
experiments will be conducted using the training and
validation partitions. The test partition remains reserved
for final evaluation.
