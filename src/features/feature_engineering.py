
from __future__ import annotations

import re
import numpy as np
import pandas as pd


def _normalise_text(series: pd.Series) -> pd.Series:
    """Standardise categorical text without changing missing values."""
    result = series.astype("string").str.strip()
    return result.replace("", pd.NA)


def _time_to_minutes(value):
    """Convert HH:MM or common time strings to minutes after midnight."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip()

    match = re.search(r"(\d{1,2}):(\d{2})", text)
    if not match:
        return np.nan

    hour = int(match.group(1))
    minute = int(match.group(2))

    if hour > 23 or minute > 59:
        return np.nan

    return hour * 60 + minute


def engineer_features(
    df: pd.DataFrame,
    cabin_class: str,
) -> pd.DataFrame:
    """
    Generate features while preserving original columns.

    cabin_class must be 'Business' or 'Economy'.
    The target remains price_numeric.
    """

    data = df.copy()

    cabin_class = cabin_class.strip().title()
    if cabin_class not in {"Business", "Economy"}:
        raise ValueError("cabin_class must be Business or Economy")

    # --------------------------------------------------
    # 1. Standardise categorical fields
    # --------------------------------------------------
    for column in ["airline", "ch_code", "from", "to", "stop"]:
        if column in data.columns:
            data[column] = _normalise_text(data[column])

    # --------------------------------------------------
    # 2. Travel date features
    # --------------------------------------------------
    if "date" in data.columns:
        travel_date = pd.to_datetime(
            data["date"],
            dayfirst=True,
            errors="coerce",
        )

        data["travel_year"] = travel_date.dt.year
        data["travel_month"] = travel_date.dt.month
        data["travel_day"] = travel_date.dt.day
        data["travel_weekday"] = travel_date.dt.dayofweek
        data["is_weekend"] = (
            travel_date.dt.dayofweek >= 5
        ).astype("int8")

        # Cyclical weekday representation
        weekday = travel_date.dt.dayofweek
        data["weekday_sin"] = np.sin(
            2 * np.pi * weekday / 7
        )
        data["weekday_cos"] = np.cos(
            2 * np.pi * weekday / 7
        )

        # Cyclical month representation
        month = travel_date.dt.month
        data["month_sin"] = np.sin(
            2 * np.pi * (month - 1) / 12
        )
        data["month_cos"] = np.cos(
            2 * np.pi * (month - 1) / 12
        )

    # --------------------------------------------------
    # 3. Departure and arrival time features
    # --------------------------------------------------
    if "dep_time" in data.columns:
        data["departure_minutes"] = (
            data["dep_time"].apply(_time_to_minutes)
        )
        data["departure_hour"] = (
            data["departure_minutes"] // 60
        )

    if "arr_time" in data.columns:
        data["arrival_minutes"] = (
            data["arr_time"].apply(_time_to_minutes)
        )
        data["arrival_hour"] = (
            data["arrival_minutes"] // 60
        )

    # Cyclical time representation
    for prefix in ["departure", "arrival"]:
        column = f"{prefix}_minutes"

        if column in data.columns:
            angle = 2 * np.pi * data[column] / 1440

            data[f"{prefix}_time_sin"] = np.sin(angle)
            data[f"{prefix}_time_cos"] = np.cos(angle)

    # --------------------------------------------------
    # 4. Route features
    # --------------------------------------------------
    if {"from", "to"}.issubset(data.columns):
        origin = data["from"].astype("string")
        destination = data["to"].astype("string")

        data["route"] = (
            origin.fillna("UNKNOWN")
            + "_TO_"
            + destination.fillna("UNKNOWN")
        )

        data["route_direction"] = data["route"]

        # Useful for route analysis, but not a distance measure.
        data["same_origin_destination"] = (
            origin.notna()
            & destination.notna()
            & (origin == destination)
        ).astype("int8")

    # --------------------------------------------------
    # 5. Duration features
    # --------------------------------------------------
    if "duration_minutes" in data.columns:
        duration = pd.to_numeric(
            data["duration_minutes"],
            errors="coerce",
        )

        data["duration_hours"] = duration / 60

        # Log transformation for skewed duration values
        data["log_duration"] = np.log1p(
            duration.clip(lower=0)
        )

    # --------------------------------------------------
    # 6. Stop features
    # --------------------------------------------------
    if "stop_count" in data.columns:
        stops = pd.to_numeric(
            data["stop_count"],
            errors="coerce",
        )

        # Preserve 2 as the source's 2+-stop category.
        data["stop_category"] = (
            stops.map({
                0: "Non-stop",
                1: "One stop",
                2: "Two or more stops",
            }).astype("string")
        )

        data["has_stop"] = (
            stops > 0
        ).astype("int8")

        data["multiple_stops"] = (
            stops >= 2
        ).astype("int8")

    # --------------------------------------------------
    # 7. Dataset and target labels
    # --------------------------------------------------
    data["cabin_class"] = cabin_class

    if "price_numeric" in data.columns:
        data["price_numeric"] = pd.to_numeric(
            data["price_numeric"],
            errors="coerce",
        )

    return data
