"""Input validation module for flight fare predictions."""

from __future__ import annotations

from typing import Any, Dict, List

from src.flight_fare.prediction.model_loader import normalize_model_key, get_model_metadata
from src.flight_fare.prediction.prediction_utils import (
    parse_clock_hour,
    parse_travel_date,
    parse_stop_count,
)

CITIES = [
    "Bangalore",
    "Chennai",
    "Delhi",
    "Hyderabad",
    "Kolkata",
    "Mumbai",
]

AIRLINES: Dict[str, List[str]] = {
    "business": ["Air India", "Vistara"],
    "economy": [
        "Air India", "AirAsia", "GO FIRST", "Indigo",
        "SpiceJet", "StarAir", "Trujet", "Vistara",
    ],
    "combined": [
        "Air India", "AirAsia", "GO FIRST", "Indigo",
        "SpiceJet", "StarAir", "Trujet", "Vistara",
    ],
}

STOP_CATEGORIES = [
    "Non-stop",
    "1-stop",
    "2+-stop",
]

CABIN_CLASSES = [
    "Business",
    "Economy",
]


def validate_prediction_inputs(inputs: Dict[str, Any], cabin_or_model: str) -> List[str]:
    """
    Validate all flight details submitted for prediction.

    Returns a list of error strings. Empty list indicates valid inputs.
    """
    errors: List[str] = []

    try:
        model_key = normalize_model_key(cabin_or_model)
    except ValueError as e:
        errors.append(str(e))
        return errors

    # Check origin
    origin = inputs.get("origin") or inputs.get("source_city") or inputs.get("from")
    if not origin:
        errors.append("Origin city is required.")
    elif origin not in CITIES:
        errors.append(f"Origin city '{origin}' is not supported. Supported cities: {', '.join(CITIES)}.")

    # Check destination
    destination = inputs.get("destination") or inputs.get("destination_city") or inputs.get("to")
    if not destination:
        errors.append("Destination city is required.")
    elif destination not in CITIES:
        errors.append(f"Destination city '{destination}' is not supported. Supported cities: {', '.join(CITIES)}.")

    if origin and destination and origin == destination:
        errors.append("Origin and destination cities must be different.")

    # Check airline
    airline = inputs.get("airline")
    valid_airlines = AIRLINES[model_key]
    if not airline:
        errors.append("Airline selection is required.")
    elif airline not in valid_airlines:
        errors.append(
            f"Airline '{airline}' is not available for {model_key.title()} Class. "
            f"Available airlines: {', '.join(valid_airlines)}."
        )

    # Check travel date
    travel_date_raw = inputs.get("travel_date") or inputs.get("date")
    if travel_date_raw is None:
        errors.append("Travel date is required.")
    else:
        try:
            parse_travel_date(travel_date_raw)
        except Exception:
            errors.append(f"Invalid travel date: '{travel_date_raw}'.")

    # Check duration
    duration_raw = inputs.get("duration_minutes") or inputs.get("duration")
    if duration_raw is None:
        errors.append("Flight duration in minutes is required.")
    else:
        try:
            duration = float(duration_raw)
            if duration <= 0:
                errors.append("Flight duration must be greater than zero.")
            elif duration > 3000:
                errors.append("Flight duration exceeds reasonable limits (max 3000 minutes).")
        except (ValueError, TypeError):
            errors.append(f"Invalid flight duration: '{duration_raw}'. Must be a positive number.")

    # Check departure and arrival times
    dep_time = inputs.get("departure_time") or inputs.get("dep_time")
    if not dep_time:
        errors.append("Departure time is required.")
    else:
        try:
            parse_clock_hour(dep_time)
        except Exception:
            errors.append(f"Invalid departure time: '{dep_time}'. Expected HH:MM clock format.")

    arr_time = inputs.get("arrival_time") or inputs.get("arr_time")
    if not arr_time:
        errors.append("Arrival time is required.")
    else:
        try:
            parse_clock_hour(arr_time)
        except Exception:
            errors.append(f"Invalid arrival time: '{arr_time}'. Expected HH:MM clock format.")

    # Check stops
    stop_val = inputs.get("stop_category") if "stop_category" in inputs else inputs.get("stop_count")
    if stop_val is None and "stop" in inputs:
        stop_val = inputs["stop"]
    if stop_val is None:
        errors.append("Number of stops is required.")
    else:
        try:
            parse_stop_count(stop_val)
        except Exception as e:
            errors.append(str(e))

    # Check cabin class for combined model
    if model_key == "combined":
        cabin_class = inputs.get("cabin_class")
        if not cabin_class:
            errors.append("Cabin class ('Business' or 'Economy') is required for the combined model.")
        elif cabin_class not in CABIN_CLASSES:
            errors.append(f"Invalid cabin class: '{cabin_class}'. Must be 'Business' or 'Economy'.")

    return errors
