
"""
LIME Explainability Analysis
Flight Fare Prediction Using Machine Learning

Runs one dataset at a time:
business, economy, combined.

Explains the largest absolute validation prediction error.
Uses training data as the LIME reference distribution.
Does not access the chronological test set.
"""

from pathlib import Path
import argparse
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models"
SPLIT_DIR = ROOT / "data" / "processed" / "splits"
OUTPUT_DIR = ROOT / "reports" / "explainability" / "lime"

DATASETS = ["business", "economy", "combined"]

NUMERIC_FEATURES = [
    "duration_minutes",
    "stop_count",
    "departure_time_sin",
    "departure_time_cos",
    "arrival_time_sin",
    "arrival_time_cos",
    "weekday_sin",
    "weekday_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
]

CATEGORICAL_FEATURES = [
    "airline",
    "from",
    "to",
    "stop_category",
]

TARGET_CANDIDATES = ["price_numeric", "price"]

BACKGROUND_SIZE = 5000
LIME_NUM_SAMPLES = 1000
BATCH_SIZE = 1000
RANDOM_STATE = 42

MISSING_CATEGORY = "__LIME_MISSING__"


# ============================================================
# HELPERS
# ============================================================

def section(message):
    print("\n" + "=" * 65, flush=True)
    print(message, flush=True)
    print("=" * 65, flush=True)


def get_target_column(data):
    for column in TARGET_CANDIDATES:
        if column in data.columns:
            return column

    raise ValueError(
        f"Target column not found. Expected: {TARGET_CANDIDATES}"
    )


def get_features(dataset, data):

    numeric = NUMERIC_FEATURES.copy()
    categorical = CATEGORICAL_FEATURES.copy()

    if dataset == "combined":
        categorical.append("cabin_class")

    features = numeric + categorical

    missing = [
        feature for feature in features
        if feature not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    return numeric, categorical, features


def category_value(value):

    if pd.isna(value):
        return MISSING_CATEGORY

    return str(value).strip()


def encode_categories(data, categorical_features, category_maps):

    encoded = data.copy()

    for column in categorical_features:

        mapping = category_maps[column]

        encoded[column] = (
            encoded[column]
            .map(category_value)
            .map(mapping)
            .astype(float)
        )

    return encoded


def main(dataset):

    total_start = time.time()

    section(f"LIME ANALYSIS: {dataset.upper()}")

    # --------------------------------------------------------
    # Load model and data
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR / dataset /
        f"{dataset}_random_forest_tuned.joblib"
    )

    train_path = SPLIT_DIR / f"{dataset}_train.csv"
    validation_path = SPLIT_DIR / f"{dataset}_validation.csv"

    print("Loading model...", flush=True)
    pipeline = joblib.load(model_path)

    print("Loading training data...", flush=True)
    train = pd.read_csv(train_path)

    print("Loading validation data...", flush=True)
    validation = pd.read_csv(validation_path)

    numeric, categorical, features = get_features(
        dataset,
        train
    )

    # Check validation features too.
    missing_validation = [
        feature for feature in features
        if feature not in validation.columns
    ]

    if missing_validation:
        raise ValueError(
            f"Validation features missing: {missing_validation}"
        )

    target_column = get_target_column(validation)

    X_train = train[features].copy()
    X_validation = validation[features].copy()

    y_validation = pd.to_numeric(
        validation[target_column],
        errors="coerce"
    )

    print(f"Training observations: {len(X_train)}", flush=True)
    print(
        f"Validation observations: {len(X_validation)}",
        flush=True
    )

    # Use single-process prediction for stability.
    if hasattr(pipeline, "named_steps"):
        if "regressor" in pipeline.named_steps:
            pipeline.named_steps["regressor"].set_params(n_jobs=1)

    # --------------------------------------------------------
    # Identify largest validation error
    # --------------------------------------------------------

    print("Finding largest validation error...", flush=True)

    valid_positions = np.flatnonzero(
        y_validation.notna().to_numpy()
    )

    predictions = np.empty(len(valid_positions), dtype=float)

    for start in range(0, len(valid_positions), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(valid_positions))
        positions = valid_positions[start:end]

        predictions[start:end] = pipeline.predict(
            X_validation.iloc[positions]
        )

        print(
            f"Predicted {end}/{len(valid_positions)}",
            flush=True
        )

    actual = y_validation.iloc[valid_positions].to_numpy()
    errors = np.abs(actual - predictions)

    worst_index = int(np.argmax(errors))
    worst_position = int(valid_positions[worst_index])

    worst_actual = float(actual[worst_index])
    worst_prediction = float(predictions[worst_index])
    worst_error = float(errors[worst_index])

    print("\nLargest validation error:", flush=True)
    print(f"Actual fare: {worst_actual:.2f}", flush=True)
    print(f"Predicted fare: {worst_prediction:.2f}", flush=True)
    print(f"Absolute error: {worst_error:.2f}", flush=True)

    # --------------------------------------------------------
    # Prepare LIME reference data
    # --------------------------------------------------------

    print("\nPreparing LIME reference data...", flush=True)

    # Numeric medians are used only to prepare LIME's input matrix.
    numeric_medians = X_train[numeric].median()

    train_numeric = (
        X_train[numeric]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(numeric_medians)
    )

    # Build categorical mappings from training and validation.
    # This allows validation-only categories to be represented.
    category_maps = {}
    categorical_names = {}
    categorical_indices = []

    for column in categorical:

        values = set(
            X_train[column].map(category_value).tolist()
        )

        values.update(
            X_validation[column].map(category_value).tolist()
        )

        categories = sorted(values)

        mapping = {
            value: index
            for index, value in enumerate(categories)
        }

        category_maps[column] = mapping

        feature_index = features.index(column)

        categorical_indices.append(feature_index)

        categorical_names[feature_index] = categories

    train_encoded = encode_categories(
        X_train[features],
        categorical,
        category_maps
    )

    lime_train = train_encoded[features].copy()

    for column in numeric:
        lime_train[column] = (
            pd.to_numeric(lime_train[column], errors="coerce")
            .fillna(numeric_medians[column])
        )

    # Sample training observations for the LIME background.
    background = lime_train.sample(
        n=min(BACKGROUND_SIZE, len(lime_train)),
        random_state=RANDOM_STATE
    )

    print(
        f"LIME background observations: {len(background)}",
        flush=True
    )

    # --------------------------------------------------------
    # Build LIME prediction function
    # --------------------------------------------------------

    def lime_predict(perturbed_data):

        perturbed = pd.DataFrame(
            perturbed_data,
            columns=features
        )

        # Restore numeric feature values.
        for column in numeric:
            perturbed[column] = pd.to_numeric(
                perturbed[column],
                errors="coerce"
            )

        # Decode categorical integer codes to original values.
        for column in categorical:

            mapping = category_maps[column]

            reverse_mapping = {
                index: value
                for value, index in mapping.items()
            }

            codes = np.rint(
                pd.to_numeric(
                    perturbed[column],
                    errors="coerce"
                ).fillna(0)
            ).astype(int)

            decoded = codes.map(reverse_mapping)

            decoded = decoded.replace(
                MISSING_CATEGORY,
                np.nan
            )

            perturbed[column] = decoded

        return pipeline.predict(perturbed[features])

    # --------------------------------------------------------
    # Initialise LIME
    # --------------------------------------------------------

    print("Initialising LIME explainer...", flush=True)

    explainer = LimeTabularExplainer(
        training_data=background.to_numpy(dtype=float),
        feature_names=features,
        categorical_features=categorical_indices,
        categorical_names=categorical_names,
        mode="regression",
        discretize_continuous=True,
        sample_around_instance=True,
        random_state=RANDOM_STATE
    )

    # --------------------------------------------------------
    # Encode the largest-error observation
    # --------------------------------------------------------

    worst_raw = X_validation.iloc[[worst_position]].copy()

    worst_encoded = encode_categories(
        worst_raw[features],
        categorical,
        category_maps
    )

    for column in numeric:
        worst_encoded[column] = pd.to_numeric(
            worst_encoded[column],
            errors="coerce"
        ).fillna(numeric_medians[column])

    worst_row = worst_encoded.iloc[0][features].to_numpy(
        dtype=float
    )

    # --------------------------------------------------------
    # Generate local explanation
    # --------------------------------------------------------

    print("Calculating local LIME explanation...", flush=True)

    lime_start = time.time()

    explanation = explainer.explain_instance(
        data_row=worst_row,
        predict_fn=lime_predict,
        num_features=15,
        num_samples=LIME_NUM_SAMPLES
    )

    print(
        f"LIME explanation completed in "
        f"{time.time() - lime_start:.2f} seconds.",
        flush=True
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    output = OUTPUT_DIR / dataset
    output.mkdir(parents=True, exist_ok=True)

    explanation_list = explanation.as_list()

    explanation_df = pd.DataFrame(
        explanation_list,
        columns=["Feature_Condition", "LIME_Contribution"]
    )

    explanation_df["Absolute_Contribution"] = (
        explanation_df["LIME_Contribution"].abs()
    )

    explanation_df = explanation_df.sort_values(
        "Absolute_Contribution",
        ascending=False
    )

    explanation_df.to_csv(
        output / "lime_local_explanation.csv",
        index=False
    )

    explanation.save_to_file(
        str(output / "lime_local_explanation.html")
    )

    fig = explanation.as_pyplot_figure()
    fig.set_size_inches(11, 7)
    fig.tight_layout()

    fig.savefig(
        output / "lime_local_explanation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    case_summary = pd.DataFrame([{
        "Dataset": dataset,
        "Validation_Row": worst_position,
        "Actual_Fare": worst_actual,
        "Predicted_Fare": worst_prediction,
        "Absolute_Error": worst_error,
        "LIME_Local_Prediction": float(
            explanation.local_pred[0]
        ),
        "LIME_Num_Samples": LIME_NUM_SAMPLES,
        "LIME_Background_Size": len(background)
    }])

    case_summary.to_csv(
        output / "lime_case_summary.csv",
        index=False
    )

    print("\nTop LIME contributions:", flush=True)
    print(explanation_df.head(10).to_string(index=False), flush=True)

    print("\nLIME analysis completed.", flush=True)
    print(f"Output directory: {output}", flush=True)
    print(
        f"Total time: {time.time() - total_start:.2f} seconds",
        flush=True
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "dataset",
        choices=DATASETS,
        help="Dataset to explain: business, economy or combined"
    )

    args = parser.parse_args()

    main(args.dataset)
