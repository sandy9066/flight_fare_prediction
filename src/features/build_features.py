
from pathlib import Path
import json

import pandas as pd

from src.features.feature_engineering import engineer_features


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data" / "interim" / "cleaned"
OUTPUT_DIR = ROOT / "data" / "engineered"

REPORT_DIR = ROOT / "reports" / "data_preparation" / "feature_engineering"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


DATASETS = {
    "business": {
        "file": INPUT_DIR / "business_clean.csv",
        "class": "Business",
    },
    "economy": {
        "file": INPUT_DIR / "economy_clean.csv",
        "class": "Economy",
    },
}


def build_feature_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    descriptions = {
        "price_numeric": (
            "Target variable: ticket fare in the original currency."
        ),
        "cabin_class": "Business or Economy dataset category.",
        "route": "Combination of origin and destination.",
        "departure_hour": "Departure hour, from 0 to 23.",
        "arrival_hour": "Arrival hour, from 0 to 23.",
        "departure_minutes": "Departure time in minutes after midnight.",
        "arrival_minutes": "Arrival time in minutes after midnight.",
        "departure_time_sin": "Cyclical representation of departure time.",
        "departure_time_cos": "Cyclical representation of departure time.",
        "arrival_time_sin": "Cyclical representation of arrival time.",
        "arrival_time_cos": "Cyclical representation of arrival time.",
        "travel_year": "Year of the scheduled travel date.",
        "travel_month": "Month of the scheduled travel date.",
        "travel_day": "Day of the month.",
        "travel_weekday": "Day of the week, Monday = 0.",
        "is_weekend": "Indicates Saturday or Sunday.",
        "weekday_sin": "Cyclical representation of weekday.",
        "weekday_cos": "Cyclical representation of weekday.",
        "month_sin": "Cyclical representation of month.",
        "month_cos": "Cyclical representation of month.",
        "duration_hours": "Flight duration converted to hours.",
        "log_duration": "Natural log of one plus duration in minutes.",
        "stop_count": "Stop category: 0, 1, or 2 (2 means 2+).",
        "stop_category": "Categorical representation of stop count.",
        "has_stop": "Indicates whether the flight has at least one stop.",
        "multiple_stops": "Indicates two or more stops.",
        "num_code": (
            "Source flight identifier. Retain for investigation; "
            "exclude from default predictors."
        ),
        "ch_code": (
            "Source airline code. Potentially redundant with airline; "
            "evaluate before model inclusion."
        ),
    }

    rows = []

    for column in df.columns:
        if column == "price_numeric":
            role = "Target"
        elif column in {"price", "cabin_class"}:
            role = "Target-related metadata"
        elif column in {"num_code"}:
            role = "Identifier - exclude by default"
        elif column in {"ch_code"}:
            role = "Potentially redundant categorical feature"
        else:
            role = "Candidate feature or source field"

        rows.append({
            "feature": column,
            "data_type": str(df[column].dtype),
            "role": role,
            "description": descriptions.get(
                column,
                "Original source field or engineered variable; "
                "assess suitability during feature selection.",
            ),
            "missing_count": int(df[column].isna().sum()),
            "unique_values": int(df[column].nunique(dropna=True)),
        })

    return pd.DataFrame(rows)


def main():
    print("=" * 65)
    print("FLIGHT FARE PREDICTION - FEATURE ENGINEERING")
    print("=" * 65)

    engineered_datasets = {}
    summary = []

    for name, config in DATASETS.items():
        print(f"\nProcessing {name.upper()}...")

        if not config["file"].exists():
            raise FileNotFoundError(
                f"Cleaned dataset not found: {config['file']}"
            )

        source = pd.read_csv(
            config["file"],
            low_memory=False,
        )

        engineered = engineer_features(
            source,
            cabin_class=config["class"],
        )

        output_path = OUTPUT_DIR / f"{name}_engineered.csv"
        engineered.to_csv(output_path, index=False)

        engineered_datasets[name] = engineered

        summary.append({
            "dataset": name,
            "source_rows": len(source),
            "engineered_rows": len(engineered),
            "source_columns": len(source.columns),
            "engineered_columns": len(engineered.columns),
            "target_missing": int(
                engineered["price_numeric"].isna().sum()
            ),
            "output_file": str(output_path.relative_to(ROOT)),
        })

        print(f"Rows: {len(engineered):,}")
        print(f"Columns: {len(engineered.columns)}")
        print(f"Saved: {output_path}")

    # Combined dataset
    combined = pd.concat(
        [
            engineered_datasets["business"],
            engineered_datasets["economy"],
        ],
        ignore_index=True,
    )

    combined_path = OUTPUT_DIR / "combined_engineered.csv"
    combined.to_csv(combined_path, index=False)

    # Feature dictionary
    dictionary = build_feature_dictionary(combined)
    dictionary.to_csv(
        REPORT_DIR / "feature_dictionary.csv",
        index=False,
    )

    # Summary
    summary.append({
        "dataset": "combined",
        "source_rows": sum(
            len(dataset) for dataset in engineered_datasets.values()
        ),
        "engineered_rows": len(combined),
        "source_columns": None,
        "engineered_columns": len(combined.columns),
        "target_missing": int(
            combined["price_numeric"].isna().sum()
        ),
        "output_file": str(combined_path.relative_to(ROOT)),
    })

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(
        REPORT_DIR / "feature_engineering_summary.csv",
        index=False,
    )

    # Engineering decisions and limitations
    report = f"""# Feature Engineering Report

## 1. Objective

Feature engineering was conducted to derive useful predictive
variables from the cleaned flight-fare datasets while preserving
the original observations and source fields.

## 2. Dataset outputs

| Dataset | Observations | Features |
|---|---:|---:|
| Business | {len(engineered_datasets['business']):,} | {len(engineered_datasets['business'].columns)} |
| Economy | {len(engineered_datasets['economy']):,} | {len(engineered_datasets['economy'].columns)} |
| Combined | {len(combined):,} | {len(combined.columns)} |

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
"""

    (REPORT_DIR / "feature_engineering_report.md").write_text(
        report,
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 65)
    print(summary_df.to_string(index=False))
    print(f"\nEngineered datasets: {OUTPUT_DIR}")
    print(f"Documentation: {REPORT_DIR}")


if __name__ == "__main__":
    main()
