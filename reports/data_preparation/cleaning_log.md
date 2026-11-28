# Cleaning Log

## Cleaning policy
- The original files in `data/raw/` are read-only and are not overwritten.
- Leading/trailing whitespace and embedded tabs/newlines are normalised in text columns.
- Only exact duplicate source rows are removed (keep the first occurrence).
- Repeated rows with matching engineered features are not deleted.
- Prices, dates, durations, times and stop descriptions are parsed into additional standardised columns.
- Invalid parsed values are flagged. Rows are not silently dropped because of a missing predictor.
- IQR outliers are not deleted automatically.

## Row reconciliation

| Dataset | Before | Exact duplicate occurrences removed | After | Invalid target rows |
|---|---:|---:|---:|---:|
| Business | 93,487 | 0 | 93,487 | 0 |
| Economy | 206,774 | 2 | 206,772 | 0 |

## Added standardised fields (not advanced engineered features)
`travel_date`, `price_numeric`, `duration_minutes`, `departure_minutes_after_midnight`, `arrival_minutes_after_midnight`, `stop_count`, `stop_type`, `via_location`, `stop_count_is_lower_bound`, and data-validity flags.

## Output datasets
- `data/interim/cleaned/business_clean.csv`
- `data/interim/cleaned/economy_clean.csv`
- `data/interim/cleaned/combined_clean.csv`

These files are cleaned and parsed source data. Route interactions, cyclical time features, month/day encodings, distance and other predictive transformations belong to the separate feature-engineering phase.
