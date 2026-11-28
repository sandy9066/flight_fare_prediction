
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.evaluation.metrics import calculate_regression_metrics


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

TARGET = "price_numeric"


def main():
    root = Path(__file__).resolve().parents[2]

    split_dir = root / "data/processed/splits"
    output_dir = root / "reports/model_development/random_forest"

    train = pd.read_csv(
        split_dir / "combined_train.csv",
        low_memory=False,
    )

    validation = pd.read_csv(
        split_dir / "combined_validation.csv",
        low_memory=False,
    )

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X_train = train[features].copy()
    X_validation = validation[features].copy()

    y_train = pd.to_numeric(
        train[TARGET], errors="coerce"
    )

    y_validation = pd.to_numeric(
        validation[TARGET], errors="coerce"
    )

    for column in NUMERIC_FEATURES:
        X_train[column] = pd.to_numeric(
            X_train[column], errors="coerce"
        )
        X_validation[column] = pd.to_numeric(
            X_validation[column], errors="coerce"
        )

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_validation = X_validation.replace(
        [np.inf, -np.inf], np.nan
    )

    valid_train = y_train.notna() & np.isfinite(y_train)
    valid_validation = (
        y_validation.notna() & np.isfinite(y_validation)
    )

    X_train = X_train.loc[valid_train]
    y_train = y_train.loc[valid_train]

    X_validation = X_validation.loc[valid_validation]
    y_validation = y_validation.loc[valid_validation]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=150,
                max_features=0.8,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    print("Training Combined Random Forest without cabin class...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    metrics = calculate_regression_metrics(
        y_validation.to_numpy(),
        predictions,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        root / "models/combined/combined_rf_without_cabin.joblib",
    )

    pd.DataFrame({
        "actual_fare": y_validation.to_numpy(),
        "predicted_fare": predictions,
        "absolute_error": np.abs(
            y_validation.to_numpy() - predictions
        ),
    }).to_csv(
        output_dir / "combined_without_cabin_predictions.csv",
        index=False,
    )

    result = {
        "model": "combined_without_cabin",
        "training_rows": len(X_train),
        "validation_rows": len(X_validation),
        **metrics,
    }

    pd.DataFrame([result]).to_csv(
        output_dir / "combined_without_cabin_metrics.csv",
        index=False,
    )

    print("\nResults without cabin class:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
