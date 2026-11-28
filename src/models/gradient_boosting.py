
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor

from src.evaluation.metrics import calculate_regression_metrics


DATASETS = ["business", "economy", "combined"]
TARGET = "price_numeric"
UNKNOWN_CATEGORY = "__UNKNOWN__"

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

MODEL_PARAMETERS = {
    "max_iter": 200,
    "learning_rate": 0.08,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 30,
    "l2_regularization": 1.0,
    "max_bins": 255,
    "early_stopping": False,
    "random_state": 42,
}


def get_features(dataset_name):
    numeric = NUMERIC_FEATURES.copy()
    categorical = CATEGORICAL_FEATURES.copy()

    if dataset_name == "combined":
        categorical.append("cabin_class")

    return numeric, categorical


def load_dataset(path, feature_columns):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path, low_memory=False)

    required = feature_columns + [TARGET]
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(
            f"Missing columns in {path.name}: {missing}"
        )

    X = df[feature_columns].copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")

    valid = y.notna() & np.isfinite(y)

    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)

    return X, y


def prepare_features(
    X_train,
    X_validation,
    numeric_features,
    categorical_features,
):
    """Fit preprocessing rules on training data only."""

    X_train = X_train.copy()
    X_validation = X_validation.copy()

    numeric_medians = {}
    categorical_levels = {}
    categorical_modes = {}

    # Numeric features: training median imputation.
    for column in numeric_features:
        train_values = pd.to_numeric(
            X_train[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        validation_values = pd.to_numeric(
            X_validation[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        median = train_values.median()

        if pd.isna(median):
            median = 0.0

        numeric_medians[column] = float(median)

        X_train[column] = train_values.fillna(median).astype(float)
        X_validation[column] = validation_values.fillna(
            median
        ).astype(float)

    # Categorical features: training mode imputation and
    # training-derived category levels.
    for column in categorical_features:
        train_values = X_train[column].astype("string").fillna(
            "__MISSING__"
        )

        validation_values = X_validation[column].astype(
            "string"
        ).fillna("__MISSING__")

        mode_values = train_values.mode()

        mode = (
            str(mode_values.iloc[0])
            if not mode_values.empty
            else "__MISSING__"
        )

        categorical_modes[column] = mode

        train_values = train_values.fillna(mode)
        validation_values = validation_values.fillna(mode)

        levels = sorted(train_values.unique().tolist())

        if UNKNOWN_CATEGORY not in levels:
            levels.append(UNKNOWN_CATEGORY)

        if len(levels) > MODEL_PARAMETERS["max_bins"]:
            raise ValueError(
                f"{column} has {len(levels)} categories, "
                f"exceeding max_bins. Review this feature."
            )

        categorical_levels[column] = levels

        validation_values = validation_values.where(
            validation_values.isin(levels),
            UNKNOWN_CATEGORY,
        )

        X_train[column] = pd.Categorical(
            train_values,
            categories=levels,
        )

        X_validation[column] = pd.Categorical(
            validation_values,
            categories=levels,
        )

    return (
        X_train,
        X_validation,
        {
            "numeric_medians": numeric_medians,
            "categorical_modes": categorical_modes,
            "categorical_levels": categorical_levels,
        },
    )


def train_and_evaluate(dataset_name, project_root):
    split_dir = project_root / "data" / "processed" / "splits"
    model_dir = project_root / "models" / dataset_name

    report_dir = (
        project_root
        / "reports"
        / "model_development"
        / "gradient_boosting"
    )

    numeric_features, categorical_features = get_features(
        dataset_name
    )

    feature_columns = numeric_features + categorical_features

    X_train, y_train = load_dataset(
        split_dir / f"{dataset_name}_train.csv",
        feature_columns,
    )

    X_validation, y_validation = load_dataset(
        split_dir / f"{dataset_name}_validation.csv",
        feature_columns,
    )

    X_train, X_validation, preprocessing_metadata = (
        prepare_features(
            X_train,
            X_validation,
            numeric_features,
            categorical_features,
        )
    )

    model = HistGradientBoostingRegressor(
        categorical_features="from_dtype",
        **MODEL_PARAMETERS,
    )

    print(
        f"Training rows: {len(X_train):,} | "
        f"Validation rows: {len(X_validation):,}"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    metrics = calculate_regression_metrics(
        y_validation.to_numpy(),
        predictions,
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # Save the model together with its preprocessing metadata.
    model_bundle = {
        "model": model,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "feature_columns": feature_columns,
        "preprocessing": preprocessing_metadata,
        "parameters": MODEL_PARAMETERS,
    }

    joblib.dump(
        model_bundle,
        model_dir / f"{dataset_name}_gradient_boosting.joblib",
    )

    prediction_df = pd.DataFrame({
        "actual_fare": y_validation.to_numpy(),
        "predicted_fare": predictions,
        "absolute_error": np.abs(
            y_validation.to_numpy() - predictions
        ),
    })

    prediction_df.to_csv(
        report_dir / f"{dataset_name}_gb_predictions.csv",
        index=False,
    )

    return {
        "dataset": dataset_name,
        "model": "hist_gradient_boosting",
        "training_rows": len(X_train),
        "validation_rows": len(X_validation),
        "features_before_encoding": len(feature_columns),
        **MODEL_PARAMETERS,
        **metrics,
    }


def main():
    project_root = Path(__file__).resolve().parents[2]

    report_dir = (
        project_root
        / "reports"
        / "model_development"
        / "gradient_boosting"
    )

    report_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for dataset_name in DATASETS:
        print("\n" + "=" * 60)
        print(f"GRADIENT BOOSTING: {dataset_name.upper()}")
        print("=" * 60)

        result = train_and_evaluate(
            dataset_name,
            project_root,
        )

        results.append(result)

        print("\nValidation performance:")
        print(f"R2:   {result['R2']:.4f}")
        print(f"MAE:  {result['MAE']:.2f}")
        print(f"RMSE: {result['RMSE']:.2f}")
        print(f"WAPE: {result['WAPE_Percent']:.2f}%")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        report_dir / "gradient_boosting_comparison.csv",
        index=False,
    )

    print("\nGradient Boosting evaluation completed.")
    print(f"Reports saved to: {report_dir}")


if __name__ == "__main__":
    main()
