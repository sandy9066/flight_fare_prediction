from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy import sparse

from src.flight_fare.prediction.model_loader import (
    load_model_and_preprocessor,
    normalize_model_key,
    get_project_root,
)
from src.flight_fare.prediction.feature_transformer import (
    build_raw_feature_dict,
    transform_features,
)

LIME_BACKGROUND_SIZE = 600
LIME_NUM_SAMPLES = 5000
RANDOM_STATE = 42

FEATURE_LABELS = {
    "duration_minutes": "Flight duration (mins)",
    "stop_count": "Number of stops",
    "departure_hour_sin": "Departure hour pattern (sin)",
    "departure_hour_cos": "Departure hour pattern (cos)",
    "arrival_hour_sin": "Arrival hour pattern (sin)",
    "arrival_hour_cos": "Arrival hour pattern (cos)",
    "weekday_sin": "Day of week (sin)",
    "weekday_cos": "Day of week (cos)",
    "days_from_start": "Days from season start",
}


def _dense(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)


def _get_model_and_preprocessor(model_name: str):
    model, prep_pkg = load_model_and_preprocessor(model_name)
    preprocessor = prep_pkg["preprocessor"]
    return model, preprocessor, prep_pkg


def _transformer_details(preprocessor):
    """Retrieve the exact input columns and fitted preprocessing steps."""
    transformer_map = {
        name: (transformer, list(columns))
        for name, transformer, columns in preprocessor.transformers_
        if name != "remainder"
    }

    if "numeric" not in transformer_map:
        raise ValueError("Numeric transformer was not found.")

    if "categorical" not in transformer_map:
        raise ValueError("Categorical transformer was not found.")

    numeric_pipeline, numeric_columns = transformer_map["numeric"]
    categorical_pipeline, categorical_columns = transformer_map["categorical"]

    numeric_imputer = numeric_pipeline.named_steps["imputer"]
    categorical_imputer = categorical_pipeline.named_steps["imputer"]
    encoder = categorical_pipeline.named_steps.get(
        "onehot", categorical_pipeline.named_steps.get("encoder")
    )

    return {
        "feature_columns": list(preprocessor.feature_names_in_),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "numeric_imputer": numeric_imputer,
        "categorical_imputer": categorical_imputer,
        "encoder": encoder,
    }


def _readable_feature_name(raw_name: str) -> str:
    """Convert transformed feature names into readable labels."""
    name = str(raw_name)

    if "__" in name:
        name = name.split("__", 1)[1]

    for column, label in FEATURE_LABELS.items():
        if name == column:
            return label

    prefixes = {
        "airline_": "Airline: ",
        "source_city_": "Origin: ",
        "destination_city_": "Destination: ",
        "cabin_class_": "Cabin class: ",
    }

    for prefix, label in prefixes.items():
        if name.startswith(prefix):
            return label + name[len(prefix):]

    return name.replace("_", " ").strip().title()


def _get_shap_values(explainer, transformed):
    values = explainer.shap_values(
        transformed,
        check_additivity=False,
    )

    if isinstance(values, list):
        values = values[0]

    values = np.asarray(values)

    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]

    return values.reshape(-1)


def _generate_shap_explanation(
    preprocessor,
    regressor,
    input_frame: pd.DataFrame,
):
    transformed = _dense(preprocessor.transform(input_frame))

    explainer = shap.TreeExplainer(
        regressor,
        feature_perturbation="tree_path_dependent",
    )

    shap_values = _get_shap_values(explainer, transformed)

    raw_names = preprocessor.get_feature_names_out()
    feature_names = [
        _readable_feature_name(name)
        for name in raw_names
    ]

    if len(feature_names) != len(shap_values):
        raise ValueError(
            "SHAP feature names and contribution counts do not match."
        )

    base_value = float(
        np.asarray(explainer.expected_value).reshape(-1)[0]
    )

    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_value,
        data=transformed[0],
        feature_names=feature_names,
    )

    plt.close("all")
    plt.figure(figsize=(11, 7))

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False,
    )

    plt.title("SHAP: Individual Fare Prediction Explanation", fontsize=14, pad=12)
    plt.tight_layout()

    image_buffer = BytesIO()
    plt.savefig(
        image_buffer,
        format="png",
        dpi=170,
        bbox_inches="tight",
    )
    plt.close("all")
    image_buffer.seek(0)

    contribution_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP contribution (INR)": shap_values,
        "Absolute contribution": np.abs(shap_values),
    }).sort_values(
        "Absolute contribution",
        ascending=False,
    ).reset_index(drop=True)

    return {
        "plot": image_buffer.getvalue(),
        "contributions": contribution_df,
        "base_value": base_value,
        "reconstructed_prediction": float(base_value + shap_values.sum()),
    }


@lru_cache(maxsize=3)
def _build_lime_context(model_name: str):
    """
    Prepare and cache a LIME training reference for one model.
    Only the model's selected training features are loaded.
    """
    regressor, preprocessor, prep_pkg = _get_model_and_preprocessor(model_name)
    details = _transformer_details(preprocessor)

    feature_columns = details["feature_columns"]
    numeric_columns = details["numeric_columns"]
    categorical_columns = details["categorical_columns"]

    root = get_project_root()
    train_path = (
        root
        / "data"
        / "processed"
        / "corrected_splits"
        / "chronological"
        / f"{model_name}_train.csv"
    )

    if not train_path.exists():
        # Fallback to local copy
        train_path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "processed"
            / "corrected_splits"
            / "chronological"
            / f"{model_name}_train.csv"
        )

    if not train_path.exists():
        raise FileNotFoundError(
            f"LIME training reference split not found: {train_path}"
        )

    # For date-enhanced models, calculate days_from_start if not already in csv
    training = pd.read_csv(train_path, low_memory=False)
    if "days_from_start" not in training.columns and "days_from_start" in feature_columns:
        from src.flight_fare.prediction.feature_transformer import CANONICAL_START_DATE
        travel_dates = pd.to_datetime(training["travel_date"])
        training["days_from_start"] = (travel_dates - pd.Timestamp(CANONICAL_START_DATE)).dt.days.astype(float)

    training = training[feature_columns].sample(
        n=min(LIME_BACKGROUND_SIZE, len(training)),
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    numeric_imputer = details["numeric_imputer"]
    categorical_imputer = details["categorical_imputer"]
    encoder = details["encoder"]

    categories = [
        [str(value) for value in values]
        for values in encoder.categories_
    ]

    category_maps = {
        column: {
            value: index
            for index, value in enumerate(categories[index])
        }
        for index, column in enumerate(categorical_columns)
    }

    lime_training = np.zeros(
        (len(training), len(feature_columns)),
        dtype=float,
    )

    categorical_indices = []
    categorical_names = {}

    numeric_stats = dict(zip(
        numeric_columns,
        numeric_imputer.statistics_,
    ))

    categorical_stats = dict(zip(
        categorical_columns,
        categorical_imputer.statistics_,
    ))

    for column_index, column in enumerate(feature_columns):
        if column in numeric_columns:
            series = pd.to_numeric(
                training[column],
                errors="coerce",
            ).fillna(numeric_stats[column])

            lime_training[:, column_index] = series.to_numpy(dtype=float)

        else:
            categorical_indices.append(column_index)
            available_categories = categories[
                categorical_columns.index(column)
            ]
            categorical_names[column_index] = available_categories

            fallback = str(categorical_stats[column])
            mapping = category_maps[column]

            encoded_column = []
            for item in training[column]:
                value = str(item) if pd.notna(item) else fallback
                encoded_column.append(
                    mapping.get(value, 0)
                )

            lime_training[:, column_index] = np.asarray(
                encoded_column,
                dtype=float,
            )

    readable_names = [
        _readable_feature_name(column)
        for column in feature_columns
    ]

    explainer = LimeTabularExplainer(
        training_data=lime_training,
        feature_names=readable_names,
        categorical_features=categorical_indices,
        categorical_names=categorical_names,
        mode="regression",
        random_state=RANDOM_STATE,
    )

    return {
        "explainer": explainer,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "categories": categories,
        "category_maps": category_maps,
        "preprocessor": preprocessor,
        "regressor": regressor,
    }


def _generate_lime_explanation(
    model_name: str,
    features: dict,
):
    context = _build_lime_context(model_name)

    feature_columns = context["feature_columns"]
    categorical_columns = context["categorical_columns"]
    numeric_columns = context["numeric_columns"]

    categories = context["categories"]
    category_maps = context["category_maps"]

    category_positions = {
        column: index
        for index, column in enumerate(categorical_columns)
    }

    instance = np.zeros(len(feature_columns), dtype=float)

    for index, column in enumerate(feature_columns):
        if column in numeric_columns:
            instance[index] = float(features[column])
        else:
            value = str(features[column])
            mapping = category_maps[column]
            if value not in mapping:
                instance[index] = 0
            else:
                instance[index] = mapping[value]

    preprocessor = context["preprocessor"]
    regressor = context["regressor"]

    def predict_perturbed(perturbed_data):
        perturbed_data = np.asarray(perturbed_data)
        decoded_rows = []

        for row in perturbed_data:
            decoded = {}
            for index, column in enumerate(feature_columns):
                if column in numeric_columns:
                    decoded[column] = float(row[index])
                else:
                    position = category_positions[column]
                    available_categories = categories[position]
                    category_index = int(round(row[index]))
                    category_index = max(
                        0,
                        min(category_index, len(available_categories) - 1),
                    )
                    decoded[column] = available_categories[category_index]
            decoded_rows.append(decoded)

        raw_frame = pd.DataFrame(decoded_rows, columns=feature_columns)
        transformed = preprocessor.transform(raw_frame)
        return regressor.predict(transformed)

    explanation = context["explainer"].explain_instance(
        data_row=instance,
        predict_fn=predict_perturbed,
        num_features=min(12, len(feature_columns)),
        num_samples=LIME_NUM_SAMPLES,
    )

    explanation_rows = []
    for term, weight in explanation.as_list():
        explanation_rows.append({
            "Factor": term,
            "LIME local weight (INR)": float(weight),
            "Absolute weight": abs(float(weight)),
        })

    explanation_df = pd.DataFrame(explanation_rows)
    if not explanation_df.empty:
        explanation_df = explanation_df.sort_values(
            "Absolute weight",
            ascending=False,
        ).reset_index(drop=True)

    local_prediction = float(
        np.asarray(explanation.local_pred).reshape(-1)[0]
    )

    return {
        "contributions": explanation_df,
        "local_prediction": local_prediction,
        "local_r2": float(explanation.score),
    }


def explain_prediction(
    inputs: dict,
    model_name: str,
    predicted_fare: Optional[float] = None,
    include_lime: bool = True,
):
    """Generate SHAP and LIME explanations for one user flight prediction."""
    model_key = normalize_model_key(model_name)
    regressor, preprocessor, prep_pkg = _get_model_and_preprocessor(model_key)

    features = build_raw_feature_dict(inputs, model_key)
    feature_columns = list(preprocessor.feature_names_in_)

    input_frame = pd.DataFrame(
        [[features[column] for column in feature_columns]],
        columns=feature_columns,
    )

    transformed_matrix = preprocessor.transform(input_frame)
    actual_model_prediction = float(regressor.predict(transformed_matrix)[0])

    shap_result = _generate_shap_explanation(
        preprocessor,
        regressor,
        input_frame,
    )

    lime_result = None
    if include_lime:
        lime_result = _generate_lime_explanation(
            model_key,
            features,
        )

    if predicted_fare is None:
        predicted_fare = actual_model_prediction

    result = {
        "model": model_key,
        "predicted_fare": float(predicted_fare),
        "model_prediction_check": actual_model_prediction,
        "shap": shap_result,
        "lime": lime_result,
    }

    if lime_result is not None:
        result["lime_prediction_difference"] = abs(
            actual_model_prediction - lime_result["local_prediction"]
        )

    return result
