
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import shap
import matplotlib.pyplot as plt
from scipy import sparse

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/combined/combined_random_forest_tuned.joblib"
DATA_PATH = ROOT / "data/processed/splits/combined_validation.csv"
OUTPUT = ROOT / "reports/explainability/shap/combined"

SAMPLE_SIZE = 50
BATCH_SIZE = 1000
RANDOM_STATE = 42

NUMERIC = [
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

CATEGORICAL = [
    "airline",
    "from",
    "to",
    "stop_category",
    "cabin_class",
]


def dense(matrix):
    if sparse.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)


def main():

    start = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("Loading Combined model...", flush=True)
    pipeline = joblib.load(MODEL_PATH)

    print("Loading Combined validation data...", flush=True)
    validation = pd.read_csv(DATA_PATH)

    features = NUMERIC + CATEGORICAL
    target = "price_numeric" if "price_numeric" in validation.columns else "price"

    X = validation[features].copy()
    y = pd.to_numeric(validation[target], errors="coerce")

    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    # Prevent multiprocessing during validation prediction
    regressor.set_params(n_jobs=1)

    print(f"Validation observations: {len(X)}", flush=True)

    # --------------------------------------------------
    # Sample raw observations before transformation
    # --------------------------------------------------

    sample = X.sample(
        n=min(SAMPLE_SIZE, len(X)),
        random_state=RANDOM_STATE
    )

    print(f"SHAP sample: {len(sample)}", flush=True)
    print("Transforming sample...", flush=True)

    X_sample = dense(preprocessor.transform(sample))

    try:
        feature_names = [
            str(name).replace("num__", "").replace("cat__", "")
            for name in preprocessor.get_feature_names_out()
        ]
    except Exception:
        feature_names = [
            f"feature_{i}" for i in range(X_sample.shape[1])
        ]

    print(f"Transformed features: {X_sample.shape[1]}", flush=True)

    # --------------------------------------------------
    # Global SHAP
    # --------------------------------------------------

    print("Initialising TreeExplainer...", flush=True)

    explainer = shap.TreeExplainer(
        regressor,
        feature_perturbation="tree_path_dependent"
    )

    print("Calculating global SHAP values...", flush=True)

    shap_start = time.time()

    values = explainer.shap_values(
        X_sample,
        check_additivity=False
    )

    if isinstance(values, list):
        values = values[0]

    values = np.asarray(values)

    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]

    print(
        f"Global SHAP completed in {time.time() - shap_start:.2f}s",
        flush=True
    )

    if values.shape != X_sample.shape:
        raise ValueError(
            f"Unexpected SHAP shape: {values.shape}"
        )

    # --------------------------------------------------
    # Global importance CSV
    # --------------------------------------------------

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": np.abs(values).mean(axis=0)
    }).sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    importance.to_csv(
        OUTPUT / "global_shap_importance.csv",
        index=False
    )

    pd.DataFrame(
        values,
        columns=feature_names
    ).to_csv(
        OUTPUT / "sample_shap_values.csv",
        index=False
    )

    print("\nTop 10 features:", flush=True)
    print(importance.head(10).to_string(index=False), flush=True)

    # --------------------------------------------------
    # Global plots
    # --------------------------------------------------

    print("Generating beeswarm plot...", flush=True)

    shap.summary_plot(
        values,
        X_sample,
        feature_names=feature_names,
        max_display=20,
        show=False
    )

    plt.title("Combined Model SHAP Summary")
    plt.tight_layout()
    plt.savefig(
        OUTPUT / "shap_summary_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print("Generating feature importance plot...", flush=True)

    shap.summary_plot(
        values,
        X_sample,
        feature_names=feature_names,
        plot_type="bar",
        max_display=20,
        show=False
    )

    plt.title("Combined Model SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(
        OUTPUT / "shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # --------------------------------------------------
    # Largest error: batch predictions to reduce memory
    # --------------------------------------------------

    print("Finding largest validation error...", flush=True)

    valid_positions = np.flatnonzero(y.notna().to_numpy())
    predictions = np.empty(len(valid_positions), dtype=float)

    for start_index in range(0, len(valid_positions), BATCH_SIZE):
        end_index = min(start_index + BATCH_SIZE, len(valid_positions))
        positions = valid_positions[start_index:end_index]

        predictions[start_index:end_index] = pipeline.predict(
            X.iloc[positions]
        )

        print(
            f"Predicted {end_index}/{len(valid_positions)} rows",
            flush=True
        )

    actual = y.iloc[valid_positions].to_numpy()
    errors = np.abs(actual - predictions)

    worst_index_in_valid = int(np.argmax(errors))
    worst_position = valid_positions[worst_index_in_valid]

    worst_actual = float(actual[worst_index_in_valid])
    worst_prediction = float(predictions[worst_index_in_valid])

    print(f"Worst actual fare: {worst_actual:.2f}", flush=True)
    print(f"Worst predicted fare: {worst_prediction:.2f}", flush=True)

    # --------------------------------------------------
    # Local SHAP for one observation
    # --------------------------------------------------

    print("Transforming worst-error observation...", flush=True)

    worst_raw = X.iloc[[worst_position]]
    worst_transformed = dense(preprocessor.transform(worst_raw))

    print("Calculating local SHAP...", flush=True)

    local_values = explainer.shap_values(
        worst_transformed,
        check_additivity=False
    )

    if isinstance(local_values, list):
        local_values = local_values[0]

    local_values = np.asarray(local_values).reshape(-1)

    base_value = float(
        np.asarray(explainer.expected_value).reshape(-1)[0]
    )

    local_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP_Value": local_values,
        "Absolute_SHAP": np.abs(local_values)
    }).sort_values(
        "Absolute_SHAP",
        ascending=False
    )

    local_df.to_csv(
        OUTPUT / "worst_error_local_shap.csv",
        index=False
    )

    explanation = shap.Explanation(
        values=local_values,
        base_values=base_value,
        data=worst_transformed[0],
        feature_names=feature_names
    )

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    plt.title("Combined Model: Largest Validation Error")
    plt.tight_layout()
    plt.savefig(
        OUTPUT / "worst_error_waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    pd.DataFrame([{
        "Dataset": "combined",
        "Validation_Row": int(worst_position),
        "Actual_Fare": worst_actual,
        "Predicted_Fare": worst_prediction,
        "Absolute_Error": abs(worst_actual - worst_prediction),
        "SHAP_Base_Value": base_value,
        "SHAP_Sample_Size": len(sample)
    }]).to_csv(
        OUTPUT / "worst_error_case_summary.csv",
        index=False
    )

    print("\nCombined SHAP analysis completed.", flush=True)
    print(f"Output directory: {OUTPUT}", flush=True)
    print(f"Total time: {time.time() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
