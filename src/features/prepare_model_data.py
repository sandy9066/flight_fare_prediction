
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data" / "engineered"
OUTPUT_DIR = ROOT / "data" / "processed" / "splits"
REPORT_DIR = ROOT / "reports" / "model_development" / "data_splitting"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "business": INPUT_DIR / "business_engineered.csv",
    "economy": INPUT_DIR / "economy_engineered.csv",
    "combined": INPUT_DIR / "combined_engineered.csv",
}


def parse_travel_dates(df, dataset_name):
    """Parse travel dates without silently accepting invalid values."""

    for column in ["travel_date_clean", "date"]:
        if column not in df.columns:
            continue

        dates = pd.to_datetime(
            df[column].astype("string"),
            dayfirst=True,
            errors="coerce",
        )

        if dates.notna().all():
            return dates.dt.normalize()

    raise ValueError(
        f"{dataset_name}: Could not parse every travel date. "
        "Check date and travel_date_clean columns."
    )


def create_date_partitions(combined_dates):
    """Assign complete calendar dates to chronological partitions."""

    unique_dates = pd.DatetimeIndex(
        combined_dates.drop_duplicates().sort_values()
    )

    total_dates = len(unique_dates)

    if total_dates < 3:
        raise ValueError("At least three distinct travel dates are required.")

    train_end = int(np.floor(total_dates * 0.70))
    validation_end = int(np.floor(total_dates * 0.85))

    train_end = max(1, min(train_end, total_dates - 2))
    validation_end = max(train_end + 1,
                         min(validation_end, total_dates - 1))

    partitions = {
        "train": unique_dates[:train_end],
        "validation": unique_dates[train_end:validation_end],
        "test": unique_dates[validation_end:],
    }

    return unique_dates, partitions


def validate_partition_order(partitions):
    """Ensure the partitions are strictly chronological."""

    train = partitions["train"]
    validation = partitions["validation"]
    test = partitions["test"]

    assert len(train) > 0
    assert len(validation) > 0
    assert len(test) > 0

    assert train.max() < validation.min()
    assert validation.max() < test.min()


def main():

    print("=" * 65)
    print("FLIGHT FARE PREDICTION - CHRONOLOGICAL DATA SPLITTING")
    print("=" * 65)

    # -------------------------------------------------
    # 1. Load engineered datasets
    # -------------------------------------------------
    datasets = {}

    for name, path in FILES.items():

        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        datasets[name] = pd.read_csv(
            path,
            low_memory=False,
        )

        print(f"Loaded {name}: {len(datasets[name]):,} rows")

    # -------------------------------------------------
    # 2. Build common date boundaries from combined data
    # -------------------------------------------------
    combined_dates = parse_travel_dates(
        datasets["combined"],
        "combined",
    )

    unique_dates, partitions = create_date_partitions(
        combined_dates
    )

    validate_partition_order(partitions)

    date_to_split = {}

    for split_name, dates in partitions.items():
        for date in dates:
            date_to_split[date] = split_name

    print(f"\nUnique travel dates: {len(unique_dates)}")

    for split_name, dates in partitions.items():
        print(
            f"{split_name.title():12}: "
            f"{len(dates)} dates "
            f"({dates.min().date()} to {dates.max().date()})"
        )

    # -------------------------------------------------
    # 3. Save date-level manifest
    # -------------------------------------------------
    manifest_rows = []

    for split_name, dates in partitions.items():

        for date in dates:
            manifest_rows.append({
                "travel_date": date.date(),
                "split": split_name,
            })

    manifest = pd.DataFrame(manifest_rows)

    manifest_path = REPORT_DIR / "date_split_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    # -------------------------------------------------
    # 4. Split all three datasets
    # -------------------------------------------------
    summary_rows = []

    for name, df in datasets.items():

        print(f"\nProcessing {name.upper()}")

        dates = parse_travel_dates(df, name)

        unknown_dates = set(dates.unique()) - set(date_to_split)

        if unknown_dates:
            raise ValueError(
                f"{name}: Contains dates absent from combined dataset."
            )

        if "price_numeric" not in df.columns:
            raise KeyError(f"{name}: price_numeric target not found.")

        if df["price_numeric"].isna().any():
            raise ValueError(f"{name}: Missing target values detected.")

        if (df["price_numeric"] <= 0).any():
            raise ValueError(
                f"{name}: Non-positive target values detected."
            )

        row_splits = dates.map(date_to_split)

        original_rows = len(df)
        split_total = 0

        for split_name in ["train", "validation", "test"]:

            mask = row_splits.eq(split_name)
            subset = df.loc[mask].copy()

            if subset.empty:
                raise ValueError(
                    f"{name}: {split_name} partition is empty."
                )

            output_path = (
                OUTPUT_DIR / f"{name}_{split_name}.csv"
            )

            subset.to_csv(output_path, index=False)

            split_total += len(subset)

            subset_dates = dates.loc[mask]

            summary_rows.append({
                "dataset": name,
                "split": split_name,
                "rows": len(subset),
                "row_percentage": round(
                    len(subset) / original_rows * 100, 2
                ),
                "unique_dates": subset_dates.nunique(),
                "start_date": subset_dates.min().date(),
                "end_date": subset_dates.max().date(),
                "target_min": subset["price_numeric"].min(),
                "target_median": subset["price_numeric"].median(),
                "target_max": subset["price_numeric"].max(),
                "output_file": str(
                    output_path.relative_to(ROOT)
                ),
            })

            print(
                f"{split_name.title():12}: "
                f"{len(subset):,} rows "
                f"({len(subset) / original_rows * 100:.2f}%)"
            )

        if split_total != original_rows:
            raise AssertionError(
                f"{name}: Row count changed during splitting."
            )

    # -------------------------------------------------
    # 5. Save split summary
    # -------------------------------------------------
    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        REPORT_DIR / "split_summary.csv",
        index=False,
    )

    # -------------------------------------------------
    # 6. Generate documentation
    # -------------------------------------------------
    report = f"""# Chronological Data Splitting Report

## 1. Objective

The engineered flight-fare datasets were divided into
training, validation and testing partitions to evaluate
model performance on later travel dates.

## 2. Splitting approach

A chronological 70/15/15 split was applied based on
unique travel dates.

Entire calendar dates were assigned to one partition.
This prevents observations from the same travel date
appearing across different partitions.

## 3. Date coverage

Total unique travel dates: {len(unique_dates)}

| Partition | Dates | Start | End |
|---|---:|---|---|
| Training | {len(partitions['train'])} | {partitions['train'].min().date()} | {partitions['train'].max().date()} |
| Validation | {len(partitions['validation'])} | {partitions['validation'].min().date()} | {partitions['validation'].max().date()} |
| Testing | {len(partitions['test'])} | {partitions['test'].min().date()} | {partitions['test'].max().date()} |

The percentages are approximate at the row level because
complete travel dates were kept together.

## 4. Dataset outputs

Each Business, Economy and Combined dataset was divided
using the same calendar boundaries.

The original columns and target variable were retained.
No imputation, scaling, encoding or feature selection
was performed during this stage.

## 5. Leakage prevention

- The test partition contains the latest travel dates.
- Test observations were not used for feature selection,
  hyperparameter tuning or model selection.
- All future preprocessing transformations must be fitted
  using training data only.
- The validation partition will be used for model comparison
  and hyperparameter selection.

## 6. Limitations

The source data covers a limited travel period.
Chronological testing therefore measures performance
on later dates within this dataset, not necessarily on
other seasons or current market conditions.

## 7. Next stage

Model preprocessing, feature selection and regression
experiments will be conducted using the training and
validation partitions. The test partition remains reserved
for final evaluation.
"""

    (REPORT_DIR / "chronological_split_report.md").write_text(
        report,
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("CHRONOLOGICAL SPLITTING COMPLETED")
    print("=" * 65)

    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Reports: {REPORT_DIR}")
    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
