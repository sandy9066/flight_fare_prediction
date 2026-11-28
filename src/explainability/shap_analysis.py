
"""
SHAP Explainability Analysis
Flight Fare Prediction Using Machine Learning

Analyses the tuned Random Forest models for:
1. Business
2. Economy
3. Combined

Outputs:
- Global SHAP feature importance
- SHAP summary beeswarm plot
- SHAP global importance bar plot
- Local explanation for the largest validation error
- Local SHAP contribution CSV

The untouched chronological test set is not used.
"""

from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from scipy import sparse

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"
VALIDATION_DIR = PROJECT_ROOT / "data" / "processed" / "splits"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "explainability" / "shap"

DATASETS = ["business", "economy", "combined"]

SAMPLE_SIZE = 150
RANDOM_STATE = 42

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

COMBINED_EXTRA_FEATURES = ["cabin_class"]

TARGET_CANDIDATES = ["price_numeric", "price"]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def print_section(message):
    print("\n" + "=" * 65, flush=True)
    print(message, flush=True)
    print("=" * 65, flush=True)


def make_dense(matrix):
    """Convert sparse transformed data to a dense NumPy array."""

    if sparse.issparse(matrix):
        return matrix.toarray()

    return np.asarray(matrix)


def load_validation_data(dataset):
    path = VALIDATION_DIR / f"{dataset}_validation.csv"

    if not path.exists():
        raise FileNotFoundError(f"Validation file not found: {path}")

    return pd.read_csv(path)


def load_model(dataset):
    path = MODEL_DIR / dataset / f"{dataset}_random_forest_tuned.joblib"

    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    return joblib.load(path)


def get_target_column(data):
    for column in TARGET_CANDIDATES:
        if column in data.columns:
            return column

    raise ValueError(
        f"No target column found. Expected one of: {TARGET_CANDIDATES}"
    )


def get_features(dataset, data):
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    if dataset == "combined":
        features += COMBINED_EXTRA_FEATURES

    missing = [column for column in features if column not in data.columns]

    if missing:
        raise ValueError(
            f"Missing model features in {dataset} validation data: {missing}"
        )

    return features


def get_shap_array(shap_values):
    """Handle SHAP output across common versions."""

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3 and shap_values.shape[-1] == 1:
        shap_values = shap_values[:, :, 0]

    return shap_values


# ============================================================
# 3. GLOBAL SHAP ANALYSIS
# ============================================================

def run_global_shap(dataset):

    print_section(f"SHAP ANALYSIS: {dataset.upper()}")

    start_total = time.time()

    # --------------------------------------------------------
    # Load model and validation data
    # --------------------------------------------------------

    print("Loading model...", flush=True)

    pipeline = load_model(dataset)

    print("Loading validation data...", flush=True)

    validation = load_validation_data(dataset)

    target_column = get_target_column(validation)
    feature_columns = get_features(dataset, validation)

    X_validation = validation[feature_columns].copy()

    print(f"Original observations: {len(X_validation)}", flush=True)

    # --------------------------------------------------------
    # Extract fitted pipeline components
    # --------------------------------------------------------

    if not hasattr(pipeline, "named_steps"):
        raise TypeError("Expected a fitted sklearn Pipeline.")

    if "preprocessor" not in pipeline.named_steps:
        raise ValueError("Pipeline does not contain 'preprocessor'.")

    if "regressor" not in pipeline.named_steps:
        raise ValueError("Pipeline does not contain 'regressor'.")

    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    # --------------------------------------------------------
    # Sample BEFORE preprocessing
    # --------------------------------------------------------

    sample_size = min(SAMPLE_SIZE, len(X_validation))

    X_sample_raw = X_validation.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    print(f"SHAP sample size: {sample_size}", flush=True)

    # --------------------------------------------------------
    # Transform sampled observations only
    # --------------------------------------------------------

    print("Transforming sampled observations...", flush=True)

    transform_start = time.time()

    transformed_sample = preprocessor.transform(X_sample_raw)
    X_sample = make_dense(transformed_sample)

    print(
        f"Transformation completed in "
        f"{time.time() - transform_start:.2f} seconds.",
        flush=True
    )

    try:
        feature_names = preprocessor.get_feature_names_out()
        feature_names = [
            str(name).replace("num__", "").replace("cat__", "")
            for name in feature_names
        ]
    except Exception:
        feature_names = [
            f"feature_{i}" for i in range(X_sample.shape[1])
        ]

    print(f"Transformed features: {X_sample.shape[1]}", flush=True)

    # --------------------------------------------------------
    # SHAP TreeExplainer
    # --------------------------------------------------------

    print("Initialising TreeExplainer...", flush=True)

    explainer = shap.TreeExplainer(
        regressor,
        feature_perturbation="tree_path_dependent"
    )

    print("Starting global SHAP calculation...", flush=True)

    shap_start = time.time()

    shap_values = explainer.shap_values(
        X_sample,
        check_additivity=False
    )

    shap_values = get_shap_array(shap_values)

    print(
        f"Global SHAP completed in "
        f"{time.time() - shap_start:.2f} seconds.",
        flush=True
    )

    if shap_values.shape != X_sample.shape:
        raise ValueError(
            f"SHAP output shape {shap_values.shape} does not match "
            f"sample shape {X_sample.shape}."
        )

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    dataset_output = OUTPUT_DIR / dataset
    dataset_output.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Global feature importance
    # --------------------------------------------------------

    importance = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": importance
    })

    importance_df = importance_df.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    importance_df.to_csv(
        dataset_output / "global_shap_importance.csv",
        index=False
    )

    print("\nTop 10 SHAP features:", flush=True)
    print(importance_df.head(10).to_string(index=False), flush=True)

    # --------------------------------------------------------
    # Beeswarm summary plot
    # --------------------------------------------------------

    print("Generating SHAP beeswarm plot...", flush=True)

    plt.figure(figsize=(11, 8))

    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        max_display=20,
        show=False
    )

    plt.title(
        f"SHAP Summary: {dataset.title()} Flight Fare Model"
    )

    plt.tight_layout()

    plt.savefig(
        dataset_output / "shap_summary_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Global importance bar plot
    # --------------------------------------------------------

    print("Generating SHAP importance plot...", flush=True)

    plt.figure(figsize=(10, 7))

    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        plot_type="bar",
        max_display=20,
        show=False
    )

    plt.title(
        f"Mean Absolute SHAP Importance: {dataset.title()}"
    )

    plt.tight_layout()

    plt.savefig(
        dataset_output / "shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Save sampled SHAP values
    # --------------------------------------------------------

    shap_df = pd.DataFrame(
        shap_values,
        columns=feature_names
    )

    shap_df.to_csv(
        dataset_output / "sample_shap_values.csv",
        index=False
    )

    # --------------------------------------------------------
    # Local explanation: largest validation error
    # --------------------------------------------------------

    print("Identifying largest validation error...", flush=True)

    y_actual = pd.to_numeric(
        validation[target_column],
        errors="coerce"
    )

    valid_mask = y_actual.notna()

    if not valid_mask.all():
        print(
            f"Skipping {int((~valid_mask).sum())} rows with invalid targets.",
            flush=True
        )

    valid_positions = np.flatnonzero(valid_mask.to_numpy())

    if len(valid_positions) == 0:
        raise ValueError("No valid target values found.")

    # Predict only rows with valid target values.
    predictions = pipeline.predict(
        X_validation.iloc[valid_positions]
    )

    actual_values = y_actual.iloc[valid_positions].to_numpy()

    absolute_errors = np.abs(actual_values - predictions)

    worst_position = valid_positions[int(np.argmax(absolute_errors))]

    worst_raw = X_validation.iloc[[worst_position]]

    worst_actual = float(y_actual.iloc[worst_position])
    worst_prediction = float(predictions[np.argmax(absolute_errors)])

    print(f"Largest error actual fare: {worst_actual:.2f}", flush=True)
    print(
        f"Largest error predicted fare: {worst_prediction:.2f}",
        flush=True
    )

    # Transform only the worst observation.
    print("Transforming worst-error observation...", flush=True)

    worst_transformed = preprocessor.transform(worst_raw)
    worst_dense = make_dense(worst_transformed)

    print("Calculating local SHAP explanation...", flush=True)

    local_start = time.time()

    local_values = explainer.shap_values(
        worst_dense,
        check_additivity=False
    )

    local_values = get_shap_array(local_values).reshape(-1)

    print(
        f"Local SHAP completed in "
        f"{time.time() - local_start:.2f} seconds.",
        flush=True
    )

    # --------------------------------------------------------
    # Save local explanation
    # --------------------------------------------------------

    base_value = np.asarray(explainer.expected_value).reshape(-1)[0]

    local_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP_Value": local_values,
        "Absolute_SHAP": np.abs(local_values)
    }).sort_values(
        "Absolute_SHAP",
        ascending=False
    )

    local_df.to_csv(
        dataset_output / "worst_error_local_shap.csv",
        index=False
    )

    # --------------------------------------------------------
    # Waterfall plot
    # --------------------------------------------------------

    print("Generating local waterfall plot...", flush=True)

    explanation = shap.Explanation(
        values=local_values,
        base_values=base_value,
        data=worst_dense[0],
        feature_names=feature_names
    )

    plt.figure(figsize=(11, 8))

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(
        f"Local SHAP Explanation: {dataset.title()} "
        f"Largest Validation Error"
    )

    plt.tight_layout()

    plt.savefig(
        dataset_output / "worst_error_waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Save local case summary
    # --------------------------------------------------------

    case_summary = pd.DataFrame([{
        "Dataset": dataset,
        "Validation_Row": int(worst_position),
        "Actual_Fare": worst_actual,
        "Predicted_Fare": worst_prediction,
        "Absolute_Error": abs(worst_actual - worst_prediction),
        "SHAP_Base_Value": float(base_value),
        "SHAP_Sample_Size": sample_size
    }])

    case_summary.to_csv(
        dataset_output / "worst_error_case_summary.csv",
        index=False
    )

    print(
        f"\nCompleted {dataset.upper()} SHAP analysis "
        f"in {time.time() - start_total:.2f} seconds.",
        flush=True
    )

    return importance_df


# ============================================================
# 4. RUN ALL DATASETS
# ============================================================

def main():

    print_section("FLIGHT FARE PREDICTION: SHAP EXPLAINABILITY")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_importance = []

    for dataset in DATASETS:

        try:
            importance_df = run_global_shap(dataset)

            importance_df.insert(0, "Dataset", dataset)

            all_importance.append(importance_df)

        except Exception as error:
            print(
                f"\nERROR in {dataset.upper()} analysis: {error}",
                flush=True
            )

            import traceback
            traceback.print_exc()

            continue

    if all_importance:

        combined_importance = pd.concat(
            all_importance,
            ignore_index=True
        )

        combined_importance.to_csv(
            OUTPUT_DIR / "all_datasets_shap_importance.csv",
            index=False
        )

    print_section("SHAP ANALYSIS FINISHED")

    print(
        f"Results directory: {OUTPUT_DIR}",
        flush=True
    )


if __name__ == "__main__":
    main()
