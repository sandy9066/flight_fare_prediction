# Exploratory Data Analysis Report

## 1. Introduction

Exploratory data analysis was conducted separately for the Business and Economy datasets.

The analysis examines data distributions, variable relationships, potential outliers and correlations.

No observations were removed during this stage.

## 2. Business Dataset

- Observations: 93,487
- Columns: 18
- Duplicate rows: 0
- Memory usage: 69.977 MB

### 2.1 Outlier assessment

| Feature | Outliers | Percentage |
|---|---:|---:|
| price_numeric | 3,650 | 3.90% |
| duration_minutes | 90 | 0.10% |
| stop_count | 9,185 | 9.82% |

### 2.2 Correlation observations

Refer to the Pearson and Spearman matrices and their corresponding heatmaps.

**Pearson associations with fare:**
- stop_count: 0.594
- duration_minutes: 0.243
- _eda_arrival_hour: 0.086
- _eda_month: -0.079
- _eda_departure_hour: 0.004

## 2. Economy Dataset

- Observations: 206,772
- Columns: 18
- Duplicate rows: 0
- Memory usage: 154.521 MB

### 2.1 Outlier assessment

| Feature | Outliers | Percentage |
|---|---:|---:|
| price_numeric | 13,750 | 6.65% |
| duration_minutes | 2,652 | 1.28% |
| stop_count | 40,147 | 19.42% |

### 2.2 Correlation observations

Refer to the Pearson and Spearman matrices and their corresponding heatmaps.

**Pearson associations with fare:**
- _eda_month: -0.577
- stop_count: 0.306
- duration_minutes: 0.289
- _eda_arrival_hour: 0.114
- _eda_departure_hour: -0.049

## 3. Interpretation and limitations

Correlation indicates association and does not establish causation or predictive usefulness.

IQR outliers are flagged for further investigation and are not automatically removed.

The correlation matrices cover numeric variables. Categorical variables require separate analysis.

## 4. Next stage

The findings will guide feature engineering, feature selection and subsequent model experiments.