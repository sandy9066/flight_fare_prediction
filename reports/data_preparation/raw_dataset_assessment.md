# Raw Dataset Assessment and Data Preparation Evidence

## Purpose
This report documents the source CSVs before model feature engineering. Parsing used for profiling is temporary and is not a final model feature matrix.

## Dataset overview

| Dataset | Rows | Columns | Exact duplicate occurrences | Missing cells | Date coverage | Unique routes |
|---|---:|---:|---:|---:|---|---:|
| Business | 93,487 | 11 | 0 | 0 | 2022-02-11 to 2022-03-31 (49 dates) | 30 |
| Economy | 206,774 | 11 | 2 | 0 | 2022-02-11 to 2022-03-31 (49 dates) | 30 |

## Column and data-type findings
The source columns are `date`, `airline`, `ch_code`, `num_code`, `dep_time`, `from`, `time_taken`, `stop`, `arr_time`, `to`, and `price`. See `tables/02_column_inventory.csv` for the dataset-specific types, cardinalities and example values.

## Data-quality findings
- Missing values, blank strings and formatting inconsistencies are reported separately in the exported tables.
- The `stop` field contains tabs/newlines and padded whitespace. It must be whitespace-normalised before parsing stop descriptions.
- Fare is text-formatted with thousands separators and must be converted to a numeric target.
- Duration is stored as text such as `02h 15m` and must be parsed into minutes.
- Dates use day-month-year formatting; departure and arrival times use 24-hour `HH:MM` formatting.
- `ch_code` maps one-to-one to `airline` in both supplied datasets (see `tables/13_airline_code_mapping.csv`); including both may duplicate the same carrier information.
- `num_code` is an identifier-like flight-number field (see `tables/14_identifier_cardinality.csv`). It is deliberately excluded from numeric correlation analysis; any later use should be categorical and tested for generalisation.

## Statistical and visual analysis
The tables include descriptive statistics, category frequencies, fare summaries by airline/route/stop type, IQR outlier flags, and Pearson/Spearman correlation matrices. Figures include fare distributions on original and log-transformed scales, duration distributions, correlation heatmaps, route-airline median-fare heatmaps, fare by airline, and fare versus duration.

## Numeric association with fare (Pearson and Spearman)
- Business Pearson correlation with fare: duration_minutes: 0.243, departure_hour: 0.008, arrival_hour: 0.087, stop_count: 0.594, travel_day_index: -0.091.
- Economy Pearson correlation with fare: duration_minutes: 0.289, departure_hour: -0.049, arrival_hour: 0.116, stop_count: 0.306, travel_day_index: -0.559.
These are descriptive pairwise associations, not causal effects or proof of feature usefulness. Nonlinear and categorical relationships are not represented by this numeric matrix.

## Interpretation rules
1. IQR outliers are flags for investigation, not automatic deletion rules.
2. Correlation matrices are descriptive. They do not establish causation or prove that a variable improves out-of-sample prediction.
3. Categorical labels are not converted into arbitrary integer codes for correlation.
4. The target `price` is included in descriptive association analysis but must never enter the predictor matrix.
5. Feature selection and final decisions must be based on training/validation data, with the chronological test period held back.

## Candidate feature decisions for the next stage
See `tables/15_feature_engineering_candidates.csv` for the full candidate register. The key preliminary decisions are:
- Standardise `stop` into stop count, stop category and an optional via-location field; test whether the via-location field adds value.
- Use source and destination separately and test a route interaction. A route key is a candidate feature, not a proven improvement.
- Test departure and arrival hour representations, including cyclical encoding, during feature engineering.
- Do not automatically use `ch_code` alongside `airline` if they are perfectly redundant.
- Do not automatically use `num_code` as an ordinary numeric predictor; test it only as a categorical/identifier feature under validation.
- Do not create booking lead time: no booking date is present in the supplied raw files.
- Do not create geographic distance unless a verified city/airport coordinate mapping is added and documented.

## Outputs
- `tables/`: machine-readable audit tables, distributions, fare matrices and correlation matrices.
- `figures/`: reproducible charts and heatmaps.
- `raw_profile_summary.json`: dataset-level facts for downstream scripts.

## Source preservation
This assessment does not modify either raw CSV. The cleaning script is a separate step and records its row-level decisions.
