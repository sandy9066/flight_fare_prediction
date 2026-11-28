"""Utility functions for time parsing, date conversion, stop mapping and math."""

from __future__ import annotations

import math
from datetime import date, datetime, time
from typing import Any, Tuple


STOP_MAPPING = {
    "non-stop": 0,
    "non stop": 0,
    "0": 0,
    "0 stops": 0,
    "zero stops": 0,
    "1-stop": 1,
    "1 stop": 1,
    "one stop": 1,
    "1": 1,
    "2+-stop": 2,
    "2+ stops": 2,
    "2-stop": 2,
    "2 stops": 2,
    "two stops": 2,
    "two or more stops": 2,
    "2": 2,
}


def parse_clock_hour(time_val: Any) -> int:
    """
    Extract the hour (0-23) from a string ("HH:MM"), time object, or datetime object.
    Matches the training-time clock-hour extraction rule: parse_clock_hour in 10_feature_engineering.py.
    """
    if isinstance(time_val, datetime):
        return time_val.hour
    if isinstance(time_val, time):
        return time_val.hour
    if isinstance(time_val, str):
        cleaned = time_val.strip()
        # Accept HH:MM or HH:MM:SS
        parts = cleaned.replace(".", ":").split(":")
        if len(parts) >= 2:
            try:
                hour = int(parts[0])
                minute = int(parts[1])
                if 0 <= hour <= 23 and 0 <= minute <= 59:
                    return hour
            except ValueError:
                pass
        # Fallback to strptime
        for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p"):
            try:
                dt = datetime.strptime(cleaned, fmt)
                return dt.hour
            except ValueError:
                continue

    raise ValueError(f"Invalid time format: '{time_val}'. Expected HH:MM clock string.")


def parse_travel_date(date_val: Any) -> date:
    """Convert input date value into a python datetime.date."""
    if isinstance(date_val, datetime):
        return date_val.date()
    if isinstance(date_val, date):
        return date_val
    if isinstance(date_val, str):
        cleaned = date_val.strip()
        # Try ISO format YYYY-MM-DD
        try:
            return date.fromisoformat(cleaned)
        except ValueError:
            pass
        # Try common Indian / standard date formats
        for fmt in ("%d-%m-%Y", "%Y/%m/%d", "%d/%m/%Y"):
            try:
                return datetime.strptime(cleaned, fmt).date()
            except ValueError:
                continue
    raise ValueError(f"Invalid travel date: '{date_val}'. Expected YYYY-MM-DD or DD-MM-YYYY format.")


def parse_stop_count(stop_val: Any) -> int:
    """
    Map user stop specification to numeric stop count: 0 (Non-stop), 1 (1-stop), 2 (2+-stop).
    Matches 10_feature_engineering.py stop_mapping.
    """
    if isinstance(stop_val, (int, float)):
        int_val = int(stop_val)
        if int_val in (0, 1, 2):
            return int_val
        if int_val > 2:
            return 2
        raise ValueError(f"Stop count must be non-negative, got {stop_val}")

    if isinstance(stop_val, str):
        cleaned = stop_val.strip().lower()
        if cleaned in STOP_MAPPING:
            return STOP_MAPPING[cleaned]

    raise ValueError(f"Unrecognised stop category: '{stop_val}'. Supported options: 'Non-stop', '1-stop', '2+-stop'.")


def compute_cyclical_features(hour: int, period: int = 24) -> Tuple[float, float]:
    """Compute sine and cosine cyclical transformations using standard 24-hour cycle."""
    angle = 2.0 * math.pi * float(hour) / float(period)
    return math.sin(angle), math.cos(angle)


def compute_weekday_cyclical(weekday: int) -> Tuple[float, float]:
    """Compute sine and cosine cyclical transformations for weekday (0=Monday, 6=Sunday)."""
    angle = 2.0 * math.pi * float(weekday) / 7.0
    return math.sin(angle), math.cos(angle)


def format_currency_inr(amount: float) -> str:
    """Format numeric fare into Indian Rupee format."""
    return f"₹ {amount:,.2f}"
