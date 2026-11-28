# Feature Engineering Report

## 1. Objective

Feature engineering was conducted to derive useful predictive
variables from the cleaned flight-fare datasets while preserving
the original observations and source fields.

## 2. Dataset outputs

| Dataset | Observations | Features |
|---|---:|---:|
| Business | 93,487 | 44 |
| Economy | 206,772 | 44 |
| Combined | 300,259 | 44 |

## 3. Engineered feature groups

- Travel date: year, month, day, weekday and weekend indicator.
- Cyclical calendar features: weekday and month.
- Flight timing: departure and arrival hour and cyclical time.
- Route: origin-destination combination.
- Duration: hours and log-transformed duration.
- Stops: numeric and categorical stop representations.

## 4. Data preservation

The feature-engineering process did not remove observations.
Original source columns were retained. The target variable
is `price_numeric`.

## 5. Important modelling considerations

- `num_code` is a flight identifier and is excluded from default
  predictors until its predictive validity is assessed.
- `ch_code` may duplicate airline information and should be
  evaluated before inclusion.
- `stop_count = 2` represents the source category `2+-stop`,
  not an exact count of two stops.
- No booking lead-time feature was created because booking-date
  information is unavailable.
- No route distance was estimated because verified airport
  coordinates were not supplied.
- Date-derived features must be evaluated using chronological
  validation to avoid misleading temporal performance.
- Fare-derived statistics must not be used as predictors because
  they could introduce target leakage.

## 6. Next stage

Feature selection and model experimentation will assess which
candidate variables improve predictive performance on validation
data. The final test set must remain untouched during this process.
