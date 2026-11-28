
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/combined/combined_random_forest_tuned.joblib"
DATA_PATH = ROOT / "data/processed/splits/combined_validation.csv"
OUTPUT = ROOT / "reports/explainability/shap/combined"

BATCH_SIZE = 1000

FEATURES = [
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
    "airline",
    "from",
    "to",
    "stop_category",
    "cabin_class",
]


def main():

    start = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("Loading Combined model...", flush=True)

    pipeline = joblib.load(MODEL_PATH)

    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    # Avoid multiprocessing during prediction
    regressor.set_params(n_jobs=1)

    print("Loading validation data...", flush=True)

    data = pd.read_csv(DATA_PATH)

    target = "price_numeric" if "price_numeric" in data.columns else "price"

    X = data[FEATURES].copy()
    y = pd.to_numeric(data[target], errors="coerce")

    valid_positions = np.flatnonzero(y.notna().to_numpy())

    predictions = np.empty(len(valid_positions), dtype=float)

    print(
        f"Predicting {len(valid_positions)} validation observations...",
        flush=True
    )

    for start_index in range(0, len(valid_positions), BATCH_SIZE):

        end_index = min(
            start_index + BATCH_SIZE,
            len(valid_positions)
        )

        positions = valid_positions[start_index:end_index]

        predictions[start_index:end_index] = pipeline.predict(
            X.iloc[positions]
        )

        print(
            f"Predicted {end_index}/{len(valid_positions)}",
            flush=True
        )

    actual = y.iloc[valid_positions].to_numpy()
    errors = np.abs(actual - predictions)

    worst_index = int(np.argmax(errors))
    worst_position = valid_positions[worst_index]

    worst_actual = float(actual[worst_index])
    worst_prediction = float(predictions[worst_index])

    print("\nLargest validation error identified.", flush=True)
    print(f"Actual fare: {worst_actual:.2f}", flush=True)
    print(f"Predicted fare: {worst_prediction:.2f}", flush=True)
    print(f"Absolute error: {errors[worst_index]:.2f}", flush=True)

    print("Transforming worst-error observation...", flush=True)

    worst_raw = X.iloc[[worst_position]]
    worst_transformed = preprocessor.transform(worst_raw)

    from scipy import sparse

    if sparse.issparse(worst_transformed):
        worst_transformed = worst_transformed.toarray()

    print("Initialising TreeExplainer...", flush=True)

    explainer = shap.TreeExplainer(
        regressor,
        feature_perturbation="tree_path_dependent"
    )

    print("Calculating local SHAP values...", flush=True)

    local_values = explainer.shap_values(
        worst_transformed,
        check_additivity=False
    )

    if isinstance(local_values, list):
        local_values = local_values[0]

    local_values = np.asarray(local_values).reshape(-1)

    feature_names = [
        str(name).replace("num__", "").replace("cat__", "")
        for name in preprocessor.get_feature_names_out()
    ]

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

    print("Generating waterfall plot...", flush=True)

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

    plt.close("all")

    pd.DataFrame([{
        "Dataset": "combined",
        "Validation_Row": int(worst_position),
        "Actual_Fare": worst_actual,
        "Predicted_Fare": worst_prediction,
        "Absolute_Error": float(errors[worst_index]),
        "SHAP_Base_Value": base_value
    }]).to_csv(
        OUTPUT / "worst_error_case_summary.csv",
        index=False
    )

    print("\nCombined local SHAP completed.", flush=True)
    print(f"Output directory: {OUTPUT}", flush=True)
    print(f"Total time: {time.time() - start:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
