
"""
Flight Fare Prediction
Pipeline: Raw Dataset Cleaning

Execution:
    python -m src.data.run_cleaning

Input:
    data/raw/business.csv
    data/raw/economy.csv

Output:
    data/interim/cleaned/
    reports/data_preparation/
"""

import json
from pathlib import Path

import pandas as pd

from src.data.cleaning import (
    clean_dataset,
    save_cleaning_outputs,
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"

CLEANED_DIR = PROJECT_ROOT / "data" / "interim" / "cleaned"

REPORT_DIR = PROJECT_ROOT / "reports" / "data_preparation"

CLEANED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. DATASET LOCATIONS
# --------------------------------------------------

DATASETS = {
    "business": RAW_DIR / "business.csv",
    "economy": RAW_DIR / "economy.csv",
}


# --------------------------------------------------
# 3. LOAD RAW DATA
# --------------------------------------------------

def load_raw_dataset(path):
    """Read source data as strings to preserve identifiers."""
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    return pd.read_csv(
        path,
        dtype="string",
        encoding="utf-8-sig",
        low_memory=False,
    )


# --------------------------------------------------
# 4. RUN CLEANING
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("FLIGHT FARE PREDICTION - DATA CLEANING")
    print("=" * 65)

    audit_records = []
    cleaned_datasets = {}
    rejected_datasets = []

    for dataset_name, dataset_path in DATASETS.items():

        print(f"\nProcessing: {dataset_name.upper()}")

        # Load raw dataset
        raw_data = load_raw_dataset(dataset_path)

        print(f"Original observations: {len(raw_data):,}")

        # Apply cleaning
        (
            cleaned,
            duplicates,
            rejected,
            audit,
        ) = clean_dataset(raw_data, dataset_name)

        # Save dataset outputs
        save_cleaning_outputs(
            cleaned=cleaned,
            duplicates=duplicates,
            rejected=rejected,
            dataset_name=dataset_name,
            output_directory=CLEANED_DIR,
        )

        cleaned_datasets[dataset_name] = cleaned
        rejected_datasets.append(rejected)

        audit_records.append(audit)

        print(
            f"Exact duplicates removed: "
            f"{audit['exact_duplicates_removed']:,}"
        )

        print(
            f"Rejected observations: "
            f"{audit['rejected_rows']:,}"
        )

        print(
            f"Final cleaned observations: "
            f"{audit['final_clean_rows']:,}"
        )

    # --------------------------------------------------
    # 5. CREATE COMBINED DATASET
    # --------------------------------------------------

    business = cleaned_datasets["business"].copy()
    economy = cleaned_datasets["economy"].copy()

    business["dataset_type"] = "Business"
    economy["dataset_type"] = "Economy"

    combined = pd.concat(
        [business, economy],
        ignore_index=True,
        sort=False,
    )

    combined.to_csv(
        CLEANED_DIR / "combined_clean.csv",
        index=False,
    )

    # --------------------------------------------------
    # 6. SAVE REJECTED RECORDS
    # --------------------------------------------------

    rejected_combined = pd.concat(
        rejected_datasets,
        ignore_index=True,
        sort=False,
    )

    rejected_combined.to_csv(
        CLEANED_DIR / "rejected_records.csv",
        index=False,
    )

    # --------------------------------------------------
    # 7. SAVE AUDIT LOG
    # --------------------------------------------------

    audit_path = REPORT_DIR / "cleaning_log.json"

    with open(audit_path, "w", encoding="utf-8") as file:
        json.dump(
            audit_records,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    # --------------------------------------------------
    # 8. GENERATE SUMMARY TABLE
    # --------------------------------------------------

    summary = pd.DataFrame(audit_records)

    summary.to_csv(
        REPORT_DIR / "cleaning_summary.csv",
        index=False,
    )

    # --------------------------------------------------
    # 9. GENERATE HUMAN-READABLE REPORT
    # --------------------------------------------------

    total_original = sum(
        x["original_rows"] for x in audit_records
    )

    total_cleaned = sum(
        x["final_clean_rows"] for x in audit_records
    )

    total_duplicates = sum(
        x["exact_duplicates_removed"] for x in audit_records
    )

    total_rejected = sum(
        x["rejected_rows"] for x in audit_records
    )

    report = f"""# Flight Fare Prediction
## Raw Dataset Cleaning Report

### 1. Overview

Two original datasets were processed independently:
Business and Economy.

### 2. Dataset Reconciliation

| Dataset | Original Rows | Exact Duplicates | Rejected | Clean Rows |
|---|---:|---:|---:|---:|
"""

    for item in audit_records:
        report += (
            f"| {item['dataset'].title()} "
            f"| {item['original_rows']:,} "
            f"| {item['exact_duplicates_removed']:,} "
            f"| {item['rejected_rows']:,} "
            f"| {item['final_clean_rows']:,} |\n"
        )

    report += f"""
| **Total** | **{total_original:,}** |
| **{total_duplicates:,}** | **{total_rejected:,}** |
| **{total_cleaned:,}** |

### 3. Cleaning Operations

The following operations were applied:

1. Standardised source column names.
2. Removed unnecessary whitespace.
3. Converted fare values to numeric.
4. Parsed travel dates using DD-MM-YYYY.
5. Standardised departure and arrival times.
6. Converted flight duration into minutes.
7. Extracted the number of stops.
8. Extracted stopover descriptions.
9. Identified exact source-level duplicate records.
10. Quarantined observations with invalid travel dates or fares.

### 4. Data Preservation

- Original raw CSV files were not modified.
- Original source columns were retained in the cleaned datasets.
- Feature-identical observations were preserved.
- Statistical outliers were not removed.
- No model features were selected or discarded.

### 5. Additional Parsing Diagnostics

"""

    for item in audit_records:
        report += f"""
#### {item['dataset'].title()}

- Duration parsing failures: {item['duration_parse_failures']}
- Stop parsing failures: {item['stop_parse_failures']}
- Departure time parsing failures: {item['departure_time_parse_failures']}
- Arrival time parsing failures: {item['arrival_time_parse_failures']}
"""

    report += """
### 6. Output Files

- business_clean.csv
- economy_clean.csv
- combined_clean.csv
- business_duplicates.csv
- economy_duplicates.csv
- rejected_records.csv

### 7. Conclusion

The cleaning stage has been completed and its outputs have
been reconciled against the original datasets.

Feature engineering, outlier treatment, feature selection
and model development are reserved for subsequent stages.
"""

    (REPORT_DIR / "cleaning_report.md").write_text(
        report,
        encoding="utf-8",
    )

    # --------------------------------------------------
    # 10. FINAL OUTPUT
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("CLEANING COMPLETED")
    print("=" * 65)

    print(f"Total original rows: {total_original:,}")
    print(f"Total exact duplicates: {total_duplicates:,}")
    print(f"Total rejected rows: {total_rejected:,}")
    print(f"Total clean rows: {total_cleaned:,}")

    print(f"\nCleaned datasets: {CLEANED_DIR}")
    print(f"Cleaning reports: {REPORT_DIR}")

    print("\nNext stage: Exploratory Data Analysis and Feature Engineering.")


if __name__ == "__main__":
    main()
