
"""
Flight Fare Prediction
Module: Data Cleaning

Purpose:
- Clean raw Business and Economy flight datasets.
- Standardise dates, times, durations, stops and prices.
- Remove exact source-level duplicates only.
- Preserve original source columns.
- Quarantine records with invalid essential fields.
- Generate detailed cleaning audit information.

No feature selection or model training is performed here.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_COLUMNS = [
    "date",
    "airline",
    "ch_code",
    "num_code",
    "dep_time",
    "from",
    "time_taken",
    "stop",
    "arr_time",
    "to",
    "price",
]


def clean_text(value):
    """Remove unnecessary whitespace from text values."""
    if pd.isna(value):
        return pd.NA

    value = str(value)
    value = re.sub(r"\s+", " ", value).strip()

    return value if value else pd.NA


def parse_price(value):
    """Convert comma-separated fare values into numeric values."""
    if pd.isna(value):
        return np.nan

    value = str(value).strip()
    value = value.replace(",", "")
    value = value.replace("₹", "")
    value = value.replace("INR", "").strip()

    return pd.to_numeric(value, errors="coerce")


def parse_date(value):
    """Parse source dates in DD-MM-YYYY format."""
    if pd.isna(value):
        return pd.NaT

    return pd.to_datetime(
        str(value).strip(),
        format="%d-%m-%Y",
        errors="coerce"
    )


def parse_time(value):
    """Validate and standardise departure/arrival times."""
    if pd.isna(value):
        return pd.NA

    value = str(value).strip()

    for fmt in ("%H:%M", "%H:%M:%S"):
        parsed = pd.to_datetime(
            value,
            format=fmt,
            errors="coerce"
        )

        if not pd.isna(parsed):
            return parsed.strftime("%H:%M")

    return pd.NA


def parse_duration(value):
    """
    Convert duration values into minutes.

    Examples:
        2h 30m -> 150
        1h     -> 60
        45m    -> 45
        2.5h   -> 150
    """
    if pd.isna(value):
        return np.nan

    value = str(value).lower().strip()

    hours = re.search(r"(\d+(?:\.\d+)?)\s*h", value)
    minutes = re.search(r"(\d+(?:\.\d+)?)\s*m", value)

    if not hours and not minutes:
        return np.nan

    hour_value = float(hours.group(1)) if hours else 0
    minute_value = float(minutes.group(1)) if minutes else 0

    total_minutes = hour_value * 60 + minute_value

    return total_minutes if total_minutes > 0 else np.nan


def parse_stops(value):
    """
    Convert original stop descriptions into numeric stop categories.

    0 = Non-stop
    1 = One stop
    2 = Two or more stops

    The value 2 represents a grouped category, not an exact count.
    """

    if pd.isna(value):
        return None

    text = str(value).strip().lower()

    if "non-stop" in text or text == "non stop":
        return 0

    if "2+" in text or "2+-stop" in text:
        return 2

    match = re.search(r"(\d+)\s*-?\s*stop", text)

    if match:
        return int(match.group(1))

    return None



def extract_stopover_locations(value):
    """Extract stopover city/airport codes from Via descriptions."""
    if pd.isna(value):
        return pd.NA

    value = str(value).strip()

    match = re.search(r"\bVia\b\s*(.*)", value, flags=re.IGNORECASE)

    if not match:
        return pd.NA

    locations = match.group(1).strip()

    return locations if locations else pd.NA


def prepare_dataset(frame):
    """
    Apply cleaning and standardisation without feature selection.

    Original source columns are retained.
    Standardised columns are added for downstream processing.
    """
    data = frame.copy()

    # 1. Standardise column names.
    data.columns = [str(col).strip().lower() for col in data.columns]

    missing_columns = [
        col for col in EXPECTED_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    # 2. Clean all textual source columns.
    text_columns = data.select_dtypes(
        include=["object", "string"]
    ).columns

    for col in text_columns:
        data[col] = data[col].map(clean_text).astype("string")

    # 3. Create standardised fields.
    data["travel_date_clean"] = data["date"].map(parse_date)

    data["departure_time_clean"] = (
        data["dep_time"].map(parse_time).astype("string")
    )

    data["arrival_time_clean"] = (
        data["arr_time"].map(parse_time).astype("string")
    )

    data["duration_minutes"] = (
        data["time_taken"].map(parse_duration)
    )

    data["stop_count"] = (
        data["stop"].map(parse_stops)
    )

    data["stopover_locations"] = (
        data["stop"].map(extract_stopover_locations).astype("string")
    )

    data["price_numeric"] = (
        data["price"].map(parse_price)
    )

    return data


def clean_dataset(frame, dataset_name):
    """
    Clean one dataset and produce:
    - Clean dataset
    - Exact duplicate records
    - Rejected records
    - Cleaning audit
    """
    original_rows = len(frame)

    # Record exact duplicates before any transformations.
    duplicate_mask = frame.duplicated(keep="first")
    duplicate_records = frame.loc[duplicate_mask].copy()

    # Remove exact duplicate source rows only.
    data = frame.loc[~duplicate_mask].copy()

    rows_after_deduplication = len(data)

    # Standardise and parse fields.
    data = prepare_dataset(data)

    # Essential fields required for supervised fare modelling.
    invalid_date = data["travel_date_clean"].isna()
    invalid_price = (
        data["price_numeric"].isna()
        | (data["price_numeric"] <= 0)
    )

    rejected_mask = invalid_date | invalid_price

    rejected_records = data.loc[rejected_mask].copy()

    if len(rejected_records):
        rejected_records["rejection_reason"] = np.select(
            [
                invalid_date.loc[rejected_mask],
                invalid_price.loc[rejected_mask],
            ],
            [
                "Invalid or missing travel date",
                "Invalid or non-positive fare",
            ],
            default="Invalid essential field"
        )

        # Include both reasons when a row fails both checks.
        both = (
            invalid_date.loc[rejected_mask]
            & invalid_price.loc[rejected_mask]
        )
        rejected_records.loc[both, "rejection_reason"] = (
            "Invalid travel date and invalid fare"
        )

    cleaned = data.loc[~rejected_mask].copy()

    # Keep date in a portable ISO representation for CSV.
    cleaned["travel_date_clean"] = (
        cleaned["travel_date_clean"].dt.strftime("%Y-%m-%d")
    )

    # Keep the original source columns and standardised fields.
    cleaned = cleaned.reset_index(drop=True)
    rejected_records = rejected_records.reset_index(drop=True)
    duplicate_records = duplicate_records.reset_index(drop=True)

    audit = {
        "dataset": dataset_name,
        "original_rows": int(original_rows),
        "original_columns": int(len(frame.columns)),
        "exact_duplicates_removed": int(duplicate_mask.sum()),
        "rows_after_deduplication": int(rows_after_deduplication),
        "invalid_dates": int(invalid_date.sum()),
        "invalid_prices": int(invalid_price.sum()),
        "rejected_rows": int(rejected_mask.sum()),
        "final_clean_rows": int(len(cleaned)),
        "duration_parse_failures": int(
            data["duration_minutes"].isna().sum()
        ),
        "stop_parse_failures": int(
            data["stop_count"].isna().sum()
        ),
        "departure_time_parse_failures": int(
            data["departure_time_clean"].isna().sum()
        ),
        "arrival_time_parse_failures": int(
            data["arrival_time_clean"].isna().sum()
        ),
        "missing_values_after_cleaning": {
            str(col): int(count)
            for col, count in cleaned.isna().sum().items()
        },
        "outliers_removed": 0,
        "feature_identical_rows_removed": 0,
    }

    return cleaned, duplicate_records, rejected_records, audit


def save_cleaning_outputs(
    cleaned,
    duplicates,
    rejected,
    dataset_name,
    output_directory
):
    """Save all cleaning outputs for one dataset."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    cleaned.to_csv(
        output_directory / f"{dataset_name}_clean.csv",
        index=False
    )

    duplicates.to_csv(
        output_directory / f"{dataset_name}_duplicates.csv",
        index=False
    )

    return output_directory
