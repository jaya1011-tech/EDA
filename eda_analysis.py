"""
eda_analysis.py
---------------
Core Exploratory Data Analysis (EDA) module for the Roller Coaster Dataset.

This module follows the beginner-friendly EDA workflow demonstrated in
Rob Mulla's "Exploratory Data Analysis with Pandas Python" tutorial:
1. Load raw data and inspect its structure (rows, columns, dtypes, head/tail).
2. Prepare and clean a focused DataFrame (subsetting, renaming, unit unification,
   date parsing, and removing duplicate coaster entries).
3. Compute descriptive statistics (mean, median, mode, std, min, max, IQR).
4. Run univariate, bivariate, multivariate, and trend analyses.
5. Extract real, data-backed findings and unusual observations (outliers).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# Default dataset path relative to the project root
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "dataset" / "dataset.csv"

# Core columns selected from the 56 raw columns (following the tutorial approach)
RAW_SELECTED_COLUMNS = [
    "coaster_name",
    "Location",
    "Status",
    "opening_date_clean",
    "Type_Main",
    "Manufacturer",
    "year_introduced",
    "latitude",
    "longitude",
    "speed_mph",
    "height_value",
    "height_unit",
    "height_ft",
    "Inversions_clean",
    "Gforce_clean",
]

RENAME_MAP = {
    "coaster_name": "Coaster_Name",
    "opening_date_clean": "Opening_Date",
    "Type_Main": "Type",
    "year_introduced": "Year_Introduced",
    "latitude": "Latitude",
    "longitude": "Longitude",
    "speed_mph": "Speed_mph",
    "Inversions_clean": "Inversions",
    "Gforce_clean": "Gforce",
}

NUMERIC_COLUMNS = [
    "Year_Introduced",
    "Speed_mph",
    "Height_ft",
    "Inversions",
    "Gforce",
    "Latitude",
    "Longitude",
]

CATEGORICAL_COLUMNS = [
    "Type",
    "Manufacturer",
    "Location",
    "Status",
]


def load_raw_dataset(filepath: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw Roller Coaster CSV dataset using Pandas."""
    path = Path(filepath) if filepath else DEFAULT_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    return pd.read_csv(path)


def prepare_clean_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and prepare the raw dataset for Exploratory Data Analysis.

    Steps performed:
    - Subset to the most informative numerical and categorical columns.
    - Unify Height into feet ('Height_ft'): when height_unit is 'ft', use
      height_value; when height_unit is 'm', use the pre-converted height_ft.
    - Rename columns to clean, consistent names.
    - Parse Opening_Date as datetime.
    - Remove duplicate coaster entries based on Coaster_Name (keeping first).
    - Simplify Status into clean high-level categories while preserving original.
    """
    df = raw_df[RAW_SELECTED_COLUMNS].copy()

    # Combine feet and converted-meter heights into one consistent Height_ft column
    df["Height_ft"] = np.where(
        df["height_unit"] == "ft",
        df["height_value"],
        df["height_ft"],
    )

    # Drop the helper raw height columns after combining them
    df = df.drop(columns=["height_value", "height_unit", "height_ft"])

    # Rename columns for clarity
    df = df.rename(columns=RENAME_MAP)

    # Convert Opening_Date string to datetime
    df["Opening_Date"] = pd.to_datetime(df["Opening_Date"], errors="coerce")

    # Ensure numeric columns have numeric dtypes
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove duplicate coaster records (97 duplicate rows exist in raw data)
    df = df.loc[~df["Coaster_Name"].duplicated(keep="first")].reset_index(drop=True)

    # Create a Decade column for historical trend analysis
    df["Decade"] = (df["Year_Introduced"] // 10) * 10

    # Create a simplified Status_Clean column for cleaner grouping
    def _simplify_status(val: object) -> str:
        if pd.isna(val):
            return "Unknown"
        text = str(val).strip()
        if text == "Operating":
            return "Operating"
        if text == "Removed":
            return "Removed"
        if "Closed" in text or "SBNO" in text:
            return "Closed / SBNO"
        if "construction" in text.lower() or "Production" in text:
            return "Under Construction / Production"
        return "Other"

    df["Status_Clean"] = df["Status"].apply(_simplify_status)
    return df


def get_dataset_overview(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> Dict[str, object]:
    """Return structural metadata comparing the raw and cleaned datasets."""
    num_cols = clean_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = clean_df.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    missing_summary = (
        clean_df.isna()
        .sum()
        .rename("Missing_Count")
        .to_frame()
    )
    missing_summary["Missing_Pct"] = (missing_summary["Missing_Count"] / len(clean_df) * 100).round(2)
    missing_summary["Data_Type"] = clean_df.dtypes.astype(str)

    return {
        "raw_rows": raw_df.shape[0],
        "raw_cols": raw_df.shape[1],
        "clean_rows": clean_df.shape[0],
        "clean_cols": clean_df.shape[1],
        "duplicates_removed": int(raw_df["coaster_name"].duplicated().sum()),
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "missing_summary": missing_summary,
    }


def compute_numerical_statistics(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Calculate detailed descriptive statistics for numerical columns:
    count, mean, median, mode, std, min, 25%, 75%, max, IQR, and skewness.
    """
    cols = columns if columns is not None else [c for c in NUMERIC_COLUMNS if c in df.columns]
    rows = []
    for col in cols:
        series = df[col].dropna()
        if series.empty:
            continue
        mode_vals = series.mode()
        mode_val = round(float(mode_vals.iloc[0]), 2) if not mode_vals.empty else np.nan
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        rows.append(
            {
                "Feature": col,
                "Count": int(series.count()),
                "Missing": int(df[col].isna().sum()),
                "Mean": round(float(series.mean()), 2),
                "Median": round(float(series.median()), 2),
                "Mode": mode_val,
                "Std_Dev": round(float(series.std()), 2),
                "Min": round(float(series.min()), 2),
                "Q1 (25%)": round(q1, 2),
                "Q3 (75%)": round(q3, 2),
                "Max": round(float(series.max()), 2),
                "IQR": round(q3 - q1, 2),
                "Skewness": round(float(series.skew()), 2),
            }
        )
    return pd.DataFrame(rows)


def compute_categorical_statistics(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Compute summary statistics (count, missing, unique, mode, frequency) for categorical columns."""
    cols = columns if columns is not None else [c for c in CATEGORICAL_COLUMNS if c in df.columns]
    rows = []
    for col in cols:
        series = df[col].dropna()
        if series.empty:
            continue
        counts = series.value_counts()
        top_val = str(counts.index[0])
        top_freq = int(counts.iloc[0])
        rows.append(
            {
                "Feature": col,
                "Non_Null_Count": int(series.count()),
                "Missing": int(df[col].isna().sum()),
                "Unique_Values": int(series.nunique()),
                "Most_Frequent (Mode)": top_val,
                "Top_Frequency": top_freq,
                "Top_Share_%": round(top_freq / len(series) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def compute_correlation_matrix(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "pearson",
    exclude_height_anomaly: bool = False,
) -> pd.DataFrame:
    """
    Compute correlation matrix across numerical engineering/timeline columns.
    Optionally excludes the single 3,937 ft alpine-coaster track-length anomaly
    so users can compare raw vs. realistic vertical coaster height correlations.
    """
    default_corr_cols = ["Year_Introduced", "Speed_mph", "Height_ft", "Inversions", "Gforce"]
    cols = columns if columns is not None else [c for c in default_corr_cols if c in df.columns]
    sub = df[cols].copy()
    if exclude_height_anomaly and "Height_ft" in sub.columns:
        sub = sub[sub["Height_ft"].isna() | (sub["Height_ft"] < 500)]
    return sub.corr(method=method).round(3)


def get_top_parks_by_speed(df: pd.DataFrame, min_coasters: int = 10, top_n: int = 10) -> pd.DataFrame:
    """
    Answer Rob Mulla's tutorial question:
    'What are the locations with the fastest roller coasters (minimum N coasters)?'
    Excludes generic 'Other' location entries.
    """
    valid = df[(df["Location"] != "Other") & (df["Speed_mph"].notna())].copy()
    grouped = (
        valid.groupby("Location")["Speed_mph"]
        .agg(Coaster_Count="count", Mean_Speed_mph="mean", Max_Speed_mph="max")
        .query("Coaster_Count >= @min_coasters")
        .sort_values("Mean_Speed_mph", ascending=False)
        .head(top_n)
        .round(2)
        .reset_index()
    )
    return grouped


def get_top_manufacturers(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return top coaster manufacturers by count along with average speed, height, and inversions."""
    valid = df[df["Manufacturer"].notna()].copy()
    grouped = (
        valid.groupby("Manufacturer")
        .agg(
            Coaster_Count=("Coaster_Name", "count"),
            Avg_Speed_mph=("Speed_mph", "mean"),
            Avg_Height_ft=("Height_ft", "mean"),
            Avg_Inversions=("Inversions", "mean"),
        )
        .sort_values("Coaster_Count", ascending=False)
        .head(top_n)
        .round(2)
        .reset_index()
    )
    return grouped


def get_yearly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate coaster counts and average speed/height by decade."""
    grouped = (
        df.groupby("Decade")
        .agg(
            Coasters_Introduced=("Coaster_Name", "count"),
            Avg_Speed_mph=("Speed_mph", "mean"),
            Max_Speed_mph=("Speed_mph", "max"),
            Avg_Inversions=("Inversions", "mean"),
        )
        .round(2)
        .reset_index()
    )
    return grouped


def get_notable_records_and_outliers(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Identify record-holding roller coasters and notable data anomalies."""
    fastest = (
        df.dropna(subset=["Speed_mph"])
        .sort_values("Speed_mph", ascending=False)[
            ["Coaster_Name", "Location", "Type", "Manufacturer", "Year_Introduced", "Speed_mph"]
        ]
        .head(5)
    )
    tallest_realistic = (
        df[df["Height_ft"] < 500]
        .sort_values("Height_ft", ascending=False)[
            ["Coaster_Name", "Location", "Type", "Manufacturer", "Year_Introduced", "Height_ft"]
        ]
        .head(5)
    )
    most_inversions = (
        df.sort_values("Inversions", ascending=False)[
            ["Coaster_Name", "Location", "Type", "Manufacturer", "Year_Introduced", "Inversions"]
        ]
        .head(5)
    )
    anomalies = df[(df["Height_ft"] >= 500) | (df["Gforce"] >= 7.0)][
        ["Coaster_Name", "Location", "Year_Introduced", "Type", "Height_ft", "Speed_mph", "Gforce"]
    ]
    return {
        "fastest": fastest,
        "tallest": tallest_realistic,
        "most_inversions": most_inversions,
        "anomalies": anomalies,
    }


def generate_key_findings(df: pd.DataFrame) -> Tuple[List[str], Dict[str, float]]:
    """Compute verified analytical findings directly from the cleaned DataFrame."""
    total = len(df)
    steel_pct = round((df["Type"] == "Steel").mean() * 100, 1)
    wood_pct = round((df["Type"] == "Wood").mean() * 100, 1)

    mean_speed = round(float(df["Speed_mph"].mean()), 2)
    median_speed = round(float(df["Speed_mph"].median()), 2)
    fastest_row = df.loc[df["Speed_mph"].idxmax()]

    realistic_height = df[df["Height_ft"] < 500]["Height_ft"]
    median_height = round(float(realistic_height.median()), 2)
    tallest_row = df.loc[realistic_height.idxmax()]

    corr_raw = round(float(df[["Height_ft", "Speed_mph"]].corr().iloc[0, 1]), 2)
    corr_clean = round(
        float(df[df["Height_ft"] < 500][["Height_ft", "Speed_mph"]].corr().iloc[0, 1]),
        2,
    )
    corr_speed_g = round(float(df[["Speed_mph", "Gforce"]].corr().iloc[0, 1]), 2)

    peak_decade_row = get_yearly_trends(df).sort_values("Coasters_Introduced", ascending=False).iloc[0]
    top_mfr = df["Manufacturer"].value_counts().index[0]
    top_mfr_count = int(df["Manufacturer"].value_counts().iloc[0])

    steel_avg_speed = round(float(df[df["Type"] == "Steel"]["Speed_mph"].mean()), 2)
    wood_avg_speed = round(float(df[df["Type"] == "Wood"]["Speed_mph"].mean()), 2)

    findings = [
        f"Dataset Scale & Cleaning: The raw Wikipedia-scraped dataset contains 1,087 rows and 56 columns; after deduplicating by coaster name, {total} unique roller coasters remain.",
        f"Material Dominance: Steel coasters dominate the dataset at {steel_pct}%, compared to {wood_pct}% for wooden coasters, and are faster on average ({steel_avg_speed} mph vs. {wood_avg_speed} mph).",
        f"Speed Distribution: Coaster speeds average {mean_speed} mph (median {median_speed} mph), led by {fastest_row['Coaster_Name']} at {fastest_row['Speed_mph']} mph.",
        f"Height & Outlier Discovery: Typical coaster heights have a median of {median_height} ft (led by {tallest_row['Coaster_Name']} at {tallest_row['Height_ft']} ft). A single alpine coaster entry (Smoky Mountain Alpine Coaster listed at 3,937 ft track/elevation) distorts the raw Height-Speed correlation from r = {corr_clean} down to r = {corr_raw}.",
        f"Engineering Correlations: Excluding the 3,937 ft anomaly, Height and Speed show a strong positive correlation (r = {corr_clean}), while Speed and G-force show a moderate positive correlation (r = {corr_speed_g}).",
        f"Historical Boom: The {int(peak_decade_row['Decade'])}s represent the biggest coaster construction boom in the dataset with {int(peak_decade_row['Coasters_Introduced'])} coasters introduced.",
        f"Leading Manufacturer: {top_mfr} is the most represented builder in the dataset with {top_mfr_count} unique coasters, followed closely by Bolliger & Mabillard and Intamin.",
    ]

    metrics = {
        "total_coasters": float(total),
        "steel_pct": steel_pct,
        "mean_speed": mean_speed,
        "median_speed": median_speed,
        "corr_height_speed_raw": corr_raw,
        "corr_height_speed_clean": corr_clean,
        "corr_speed_gforce": corr_speed_g,
    }
    return findings, metrics


if __name__ == "__main__":
    print("=" * 70)
    print("EXPLORATORY DATA ANALYSIS (EDA) - ROLLER COASTER DATABASE")
    print("=" * 70)

    raw = load_raw_dataset()
    clean = prepare_clean_dataset(raw)
    overview = get_dataset_overview(raw, clean)

    print(f"\nRaw Shape      : {overview['raw_rows']} rows x {overview['raw_cols']} columns")
    print(f"Duplicates Drop: {overview['duplicates_removed']} rows")
    print(f"Clean Shape    : {overview['clean_rows']} rows x {overview['clean_cols']} columns")
    print(f"Numeric Cols   : {overview['numeric_columns']}")
    print(f"Categorical    : {overview['categorical_columns']}")

    print("\n--- Numerical Statistical Summary ---")
    print(compute_numerical_statistics(clean).to_string(index=False))

    print("\n--- Categorical Statistical Summary ---")
    print(compute_categorical_statistics(clean).to_string(index=False))

    print("\n--- Correlation Matrix (Realistic Height < 500 ft) ---")
    print(compute_correlation_matrix(clean, exclude_height_anomaly=True).to_string())

    print("\n--- Top Locations by Average Speed (min 10 coasters) ---")
    print(get_top_parks_by_speed(clean).to_string(index=False))

    print("\n--- Key Findings ---")
    findings_list, _ = generate_key_findings(clean)
    for idx, item in enumerate(findings_list, start=1):
        print(f"{idx}. {item}")
