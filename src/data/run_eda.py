

"""
This script:
    1. Profiles both datasets.
    2. Generates descriptive statistics.
    3. Examines categorical distributions.
    4. Analyses fare distributions.
    5. Investigates outliers.
    6. Creates Pearson and Spearman correlation matrices.
    7. Generates heatmaps and bivariate plots.
    8. Produces a consolidated Markdown report.

No observations are removed or modified.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


warnings.filterwarnings("ignore", category=FutureWarning)

sns.set_theme(style="whitegrid", context="notebook")

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "interim" / "cleaned"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "data_preparation" / "eda"

FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
DESCRIPTIVE_DIR = OUTPUT_DIR / "descriptive_statistics"
CORRELATION_DIR = OUTPUT_DIR / "correlation"

DATASETS = {
    "business": INPUT_DIR / "business_clean.csv",
    "economy": INPUT_DIR / "economy_clean.csv",
}

for directory in [
    FIGURES_DIR,
    TABLES_DIR,
    DESCRIPTIVE_DIR,
    CORRELATION_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_dataset(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {path}\n"
            "Run the data cleaning pipeline first."
        )

    return pd.read_csv(path, low_memory=False)


# --------------------------------------------------
# 3. CREATE TEMPORARY ANALYTICAL VARIABLES
# --------------------------------------------------

def prepare_eda_data(df):

    data = df.copy()

    data["price_numeric"] = pd.to_numeric(
        data["price_numeric"], errors="coerce"
    )

    data["duration_minutes"] = pd.to_numeric(
        data["duration_minutes"], errors="coerce"
    )

    data["stop_count"] = pd.to_numeric(
        data["stop_count"], errors="coerce"
    )

    # Parse date for analytical grouping.
    data["_eda_date"] = pd.to_datetime(
        data["travel_date_clean"], errors="coerce"
    )

    data["_eda_month"] = data["_eda_date"].dt.month

    data["_eda_weekday"] = data["_eda_date"].dt.day_name()

    data["_eda_day"] = data["_eda_date"].dt.day

    # Extract departure and arrival hours.
    for source, target in [
        ("departure_time_clean", "_eda_departure_hour"),
        ("arrival_time_clean", "_eda_arrival_hour"),
    ]:

        parsed = pd.to_datetime(
            data[source],
            format="%H:%M",
            errors="coerce",
        )

        data[target] = parsed.dt.hour

    # Temporary log transformation for fare distribution.
    data["_eda_log_price"] = np.log1p(
        data["price_numeric"].clip(lower=0)
    )

    return data


# --------------------------------------------------
# 4. DATASET PROFILE
# --------------------------------------------------

def dataset_profile(df, name):

    output = {
        "dataset": name,
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2), 3
        ),
    }

    overview = pd.DataFrame({
        "column": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "non_null_count": df.notna().sum().values,
        "missing_count": df.isna().sum().values,
        "missing_percentage": (
            df.isna().mean().values * 100
        ).round(3),
        "unique_values": df.nunique(dropna=True).values,
    })

    return output, overview


# --------------------------------------------------
# 5. DESCRIPTIVE STATISTICS
# --------------------------------------------------

def descriptive_analysis(df, name):

    numeric = df.select_dtypes(include=np.number)

    statistics = numeric.describe(
        percentiles=[
            0.05,
            0.25,
            0.50,
            0.75,
            0.95,
        ]
    ).T

    statistics["median"] = numeric.median()
    statistics["variance"] = numeric.var()
    statistics["skewness"] = numeric.skew()
    statistics["kurtosis"] = numeric.kurtosis()

    statistics.to_csv(
        DESCRIPTIVE_DIR / f"{name}_descriptive_statistics.csv"
    )

    return statistics


# --------------------------------------------------
# 6. MISSING VALUE ANALYSIS
# --------------------------------------------------

def missing_value_analysis(df, name):

    result = pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isna().sum().values,
        "missing_percentage": (
            df.isna().mean().values * 100
        ).round(4),
    })

    result.to_csv(
        TABLES_DIR / f"{name}_missing_values.csv",
        index=False,
    )

    return result


# --------------------------------------------------
# 7. FARE DISTRIBUTION
# --------------------------------------------------

def fare_distribution_analysis(df, name):

    price = df["price_numeric"].dropna()

    if price.empty:
        return

    # Original fare histogram.
    plt.figure(figsize=(11, 6))

    sns.histplot(
        price,
        bins=50,
        kde=True,
    )

    plt.title(f"{name.title()} Fare Distribution")
    plt.xlabel("Fare")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}_fare_distribution.png",
        dpi=300,
    )

    plt.close()

    # Log-transformed distribution.
    plt.figure(figsize=(11, 6))

    sns.histplot(
        np.log1p(price),
        bins=50,
        kde=True,
    )

    plt.title(f"{name.title()} Log-Transformed Fare Distribution")
    plt.xlabel("log(1 + Fare)")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}_log_fare_distribution.png",
        dpi=300,
    )

    plt.close()

    # Fare boxplot.
    plt.figure(figsize=(10, 5))

    sns.boxplot(x=price)

    plt.title(f"{name.title()} Fare Boxplot")
    plt.xlabel("Fare")
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}_fare_boxplot.png",
        dpi=300,
    )

    plt.close()


# --------------------------------------------------
# 8. CATEGORICAL ANALYSIS
# --------------------------------------------------

def categorical_analysis(df, name):

    categorical_columns = [
        "airline",
        "ch_code",
        "from",
        "to",
        "stop",
        "stop_count",
        "stopover_locations",
    ]

    for column in categorical_columns:

        if column not in df.columns:
            continue

        frequency = (
            df[column]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .rename_axis(column)
            .reset_index(name="frequency")
        )

        frequency["percentage"] = (
            frequency["frequency"] / len(df) * 100
        ).round(3)

        frequency.to_csv(
            TABLES_DIR / f"{name}_{column}_frequency.csv",
            index=False,
        )

        # Plot top 15 categories.
        plot_data = frequency.head(15).sort_values("frequency")

        plt.figure(figsize=(10, 6))

        sns.barplot(
            data=plot_data,
            x="frequency",
            y=column,
        )

        plt.title(
            f"{name.title()} Distribution: {column}"
        )

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"{name}_{column}_distribution.png",
            dpi=300,
        )

        plt.close()


# --------------------------------------------------
# 9. OUTLIER ANALYSIS
# --------------------------------------------------

def outlier_analysis(df, name):

    columns = [
        "price_numeric",
        "duration_minutes",
        "stop_count",
    ]

    records = []

    for column in columns:

        values = pd.to_numeric(
            df[column], errors="coerce"
        ).dropna()

        if values.empty:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = values[
            (values < lower) | (values > upper)
        ]

        records.append({
            "feature": column,
            "minimum": values.min(),
            "maximum": values.max(),
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": len(outliers),
            "outlier_percentage": (
                len(outliers) / len(values) * 100
            ),
        })

        plt.figure(figsize=(10, 5))

        sns.boxplot(x=values)

        plt.title(
            f"{name.title()} Outlier Analysis: {column}"
        )

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"{name}_{column}_outliers.png",
            dpi=300,
        )

        plt.close()

    result = pd.DataFrame(records)

    result.to_csv(
        TABLES_DIR / f"{name}_outlier_analysis.csv",
        index=False,
    )

    return result


# --------------------------------------------------
# 10. CORRELATION MATRICES
# --------------------------------------------------

def correlation_analysis(df, name):

    numeric_columns = [
        "price_numeric",
        "duration_minutes",
        "stop_count",
        "_eda_departure_hour",
        "_eda_arrival_hour",
        "_eda_month",
        "_eda_weekday",
    ]

    available = [
        col for col in numeric_columns
        if col in df.columns
    ]

    numeric = df[available].apply(
        pd.to_numeric, errors="coerce"
    )

    # Pearson correlation.
    pearson = numeric.corr(
        method="pearson",
        min_periods=2,
    )

    pearson.to_csv(
        CORRELATION_DIR / f"{name}_pearson_matrix.csv"
    )

    plt.figure(figsize=(11, 8))

    sns.heatmap(
        pearson,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
    )

    plt.title(
        f"{name.title()} Pearson Correlation Heatmap"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}_pearson_heatmap.png",
        dpi=300,
    )

    plt.close()

    # Spearman correlation.
    spearman = numeric.corr(
        method="spearman",
        min_periods=2,
    )

    spearman.to_csv(
        CORRELATION_DIR / f"{name}_spearman_matrix.csv"
    )

    plt.figure(figsize=(11, 8))

    sns.heatmap(
        spearman,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
    )

    plt.title(
        f"{name.title()} Spearman Correlation Heatmap"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}_spearman_heatmap.png",
        dpi=300,
    )

    plt.close()

    return pearson, spearman


# --------------------------------------------------
# 11. BIVARIATE ANALYSIS
# --------------------------------------------------

def bivariate_analysis(df, name):

    # Fare versus duration.
    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="duration_minutes",
        y="price_numeric",
        alpha=0.25,
        s=15,
    )

    plt.title(
        f"{name.title()}: Fare versus Flight Duration"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}_fare_vs_duration.png",
        dpi=300,
    )

    plt.close()

    # Fare versus number of stops.
    plt.figure(figsize=(9, 6))

    sns.boxplot(
        data=df,
        x="stop_count",
        y="price_numeric",
    )

    plt.title(
        f"{name.title()}: Fare by Number of Stops"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}_fare_by_stops.png",
        dpi=300,
    )

    plt.close()

    # Fare by airline.
    if "airline" in df.columns:

        plt.figure(figsize=(11, 6))

        sns.boxplot(
            data=df,
            x="airline",
            y="price_numeric",
        )

        plt.title(
            f"{name.title()}: Fare by Airline"
        )

        plt.xticks(rotation=35, ha="right")

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"{name}_fare_by_airline.png",
            dpi=300,
        )

        plt.close()

    # Fare by departure hour.
    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=df,
        x="_eda_departure_hour",
        y="price_numeric",
    )

    plt.title(
        f"{name.title()}: Fare by Departure Hour"
    )

    plt.xlabel("Departure Hour")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}_fare_by_departure_hour.png",
        dpi=300,
    )

    plt.close()


# --------------------------------------------------
# 12. ROUTE-LEVEL ANALYSIS
# --------------------------------------------------

def route_analysis(df, name):

    data = df.copy()

    data["_route"] = (
        data["from"].astype("string")
        + " -> "
        + data["to"].astype("string")
    )

    route_summary = (
        data.groupby("_route", dropna=False)
        .agg(
            observations=("price_numeric", "size"),
            mean_fare=("price_numeric", "mean"),
            median_fare=("price_numeric", "median"),
            fare_std=("price_numeric", "std"),
            mean_duration=("duration_minutes", "mean"),
        )
        .reset_index()
        .rename(columns={"_route": "route"})
        .sort_values("observations", ascending=False)
    )

    route_summary.to_csv(
        TABLES_DIR / f"{name}_route_fare_summary.csv",
        index=False,
    )

    # Display only the 15 most frequent routes.
    top_routes = route_summary.head(15)

    if not top_routes.empty:

        plt.figure(figsize=(12, 7))

        sns.barplot(
            data=top_routes.sort_values("median_fare"),
            x="median_fare",
            y="route",
        )

        plt.title(
            f"{name.title()}: Median Fare by Frequent Route"
        )

        plt.xlabel("Median Fare")
        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"{name}_route_median_fare.png",
            dpi=300,
        )

        plt.close()

    return route_summary


# --------------------------------------------------
# 13. GENERATE MARKDOWN REPORT
# --------------------------------------------------

def generate_report(results):

    report = [
        "# Exploratory Data Analysis Report",
        "",
        "## 1. Introduction",
        "",
        "Exploratory data analysis was conducted separately "
        "for the Business and Economy datasets.",
        "",
        "The analysis examines data distributions, variable "
        "relationships, potential outliers and correlations.",
        "",
        "No observations were removed during this stage.",
        "",
    ]

    for name, result in results.items():

        profile = result["profile"]
        outliers = result["outliers"]

        report.extend([
            f"## 2. {name.title()} Dataset",
            "",
            f"- Observations: {profile['rows']:,}",
            f"- Columns: {profile['columns']}",
            f"- Duplicate rows: {profile['duplicate_rows']}",
            f"- Memory usage: {profile['memory_mb']} MB",
            "",
            "### 2.1 Outlier assessment",
            "",
            "| Feature | Outliers | Percentage |",
            "|---|---:|---:|",
        ])

        for _, row in outliers.iterrows():

            report.append(
                f"| {row['feature']} "
                f"| {row['outlier_count']:,} "
                f"| {row['outlier_percentage']:.2f}% |"
            )

        report.extend([
            "",
            "### 2.2 Correlation observations",
            "",
            "Refer to the Pearson and Spearman matrices "
            "and their corresponding heatmaps.",
            "",
        ])

        corr = result["pearson"]

        if "price_numeric" in corr.columns:

            associations = (
                corr["price_numeric"]
                .drop("price_numeric")
                .dropna()
                .sort_values(
                    key=lambda x: x.abs(),
                    ascending=False,
                )
            )

            report.append(
                "**Pearson associations with fare:**"
            )

            for feature, value in associations.items():

                report.append(
                    f"- {feature}: {value:.3f}"
                )

            report.append("")

    report.extend([
        "## 3. Interpretation and limitations",
        "",
        "Correlation indicates association and does not "
        "establish causation or predictive usefulness.",
        "",
        "IQR outliers are flagged for further investigation "
        "and are not automatically removed.",
        "",
        "The correlation matrices cover numeric variables. "
        "Categorical variables require separate analysis.",
        "",
        "## 4. Next stage",
        "",
        "The findings will guide feature engineering, "
        "feature selection and subsequent model experiments.",
    ])

    (OUTPUT_DIR / "EDA_REPORT.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )


# --------------------------------------------------
# 14. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("FLIGHT FARE PREDICTION - EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    results = {}

    for name, path in DATASETS.items():

        print(f"\nAnalysing {name.upper()} dataset...")

        raw = load_dataset(path)

        df = prepare_eda_data(raw)

        profile, overview = dataset_profile(raw, name)

        overview.to_csv(
            TABLES_DIR / f"{name}_column_overview.csv",
            index=False,
        )

        missing_value_analysis(df, name)

        descriptive_analysis(df, name)

        fare_distribution_analysis(df, name)

        categorical_analysis(df, name)

        outliers = outlier_analysis(df, name)

        pearson, spearman = correlation_analysis(df, name)

        bivariate_analysis(df, name)

        route_summary = route_analysis(df, name)

        results[name] = {
            "profile": profile,
            "outliers": outliers,
            "pearson": pearson,
            "spearman": spearman,
            "routes": route_summary,
        }

        print(f"{name.title()} EDA completed.")

    # Combined report.
    generate_report(results)

    print("\n" + "=" * 65)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"Reports saved in: {OUTPUT_DIR}")

    print("\nNext stage: Feature Engineering.")


if __name__ == "__main__":
    main()
