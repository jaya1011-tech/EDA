"""
visualizations.py
-----------------
Reusable Matplotlib and Seaborn visualization module for the Roller Coaster EDA project.

Every function returns a Matplotlib Figure object so it can be displayed inside
the interactive Streamlit dashboard (app.py) or saved to disk for the EDA report.
"""

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from eda_analysis import (
    compute_correlation_matrix,
    get_top_manufacturers,
    get_top_parks_by_speed,
    get_yearly_trends,
    load_raw_dataset,
    prepare_clean_dataset,
)

# Apply a clean, readable visual theme across all charts
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 11

PRETTY_LABELS = {
    "Speed_mph": "Speed (mph)",
    "Height_ft": "Height (ft)",
    "Year_Introduced": "Year Introduced",
    "Inversions": "Number of Inversions",
    "Gforce": "G-Force (G)",
    "Type": "Track Material (Type)",
    "Status_Clean": "Operating Status",
    "Manufacturer": "Manufacturer",
    "Location": "Park Location",
}


def _label(col: str) -> str:
    """Return a clean human-readable axis/title label for a column name."""
    return PRETTY_LABELS.get(col, col.replace("_", " "))


def _filtered_height_series(df: pd.DataFrame, col: str, exclude_height_anomaly: bool) -> pd.DataFrame:
    """Optionally exclude the 3,937 ft alpine-coaster height outlier when plotting Height_ft."""
    if exclude_height_anomaly and col == "Height_ft" and "Height_ft" in df.columns:
        return df[df["Height_ft"].isna() | (df["Height_ft"] < 500)].copy()
    return df


def plot_histogram_kde(
    df: pd.DataFrame,
    column: str = "Speed_mph",
    bins: int = 25,
    exclude_height_anomaly: bool = True,
) -> plt.Figure:
    """Univariate histogram with KDE curve and mean/median reference lines."""
    work_df = _filtered_height_series(df, column, exclude_height_anomaly)
    data = work_df[column].dropna()

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.histplot(data, bins=bins, kde=True, color="#2563EB", edgecolor="white", ax=ax)

    mean_val = data.mean()
    median_val = data.median()
    ax.axvline(mean_val, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.2f}")
    ax.axvline(median_val, color="#059669", linestyle="-.", linewidth=1.8, label=f"Median: {median_val:.2f}")

    suffix = " (Excl. 3,937 ft Anomaly)" if (exclude_height_anomaly and column == "Height_ft") else ""
    ax.set_title(f"Distribution of {_label(column)}{suffix}")
    ax.set_xlabel(_label(column))
    ax.set_ylabel("Number of Roller Coasters")
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


def plot_univariate_boxplot(
    df: pd.DataFrame,
    column: str = "Speed_mph",
    exclude_height_anomaly: bool = True,
) -> plt.Figure:
    """Univariate horizontal box plot highlighting quartiles and outliers."""
    work_df = _filtered_height_series(df, column, exclude_height_anomaly)
    data = work_df[column].dropna()

    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    sns.boxplot(x=data, color="#0EA5E9", width=0.45, ax=ax)
    suffix = " (Excl. 3,937 ft Anomaly)" if (exclude_height_anomaly and column == "Height_ft") else ""
    ax.set_title(f"Box Plot of {_label(column)}{suffix}")
    ax.set_xlabel(_label(column))
    fig.tight_layout()
    return fig


def plot_countplot(
    df: pd.DataFrame,
    column: str = "Type",
    top_n: int = 10,
) -> plt.Figure:
    """Count plot for categorical or discrete variables (sorted by frequency)."""
    series = df[column].dropna()
    order = series.value_counts().head(top_n).index.tolist()

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    sns.countplot(
        data=df[df[column].isin(order)],
        y=column,
        order=order,
        hue=column,
        palette="viridis",
        legend=False,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, padding=4, fontsize=9)

    ax.set_title(f"Top {len(order)} Categories in {_label(column)}")
    ax.set_xlabel("Number of Roller Coasters")
    ax.set_ylabel(_label(column))
    ax.set_xlim(0, series.value_counts().head(top_n).max() * 1.12)
    fig.tight_layout()
    return fig


def plot_type_pie_chart(df: pd.DataFrame) -> plt.Figure:
    """Pie chart showing the share of Steel, Wood, and Other roller coasters."""
    counts = df["Type"].value_counts()
    colors = ["#2563EB", "#D97706", "#64748B"]

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=colors[: len(counts)],
        wedgeprops={"edgecolor": "white", "linewidth": 1.8},
        pctdistance=0.65,
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontweight("bold")
        autotext.set_fontsize(11)

    ax.set_title("Share of Roller Coasters by Track Material (Type)")
    ax.legend(
        wedges,
        [f"{k}: {v:,} ({v / counts.sum() * 100:.1f}%)" for k, v in counts.items()],
        title="Coaster Type",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
    )
    fig.tight_layout()
    return fig


def plot_scatter(
    df: pd.DataFrame,
    x_col: str = "Height_ft",
    y_col: str = "Speed_mph",
    hue_col: Optional[str] = "Type",
    exclude_height_anomaly: bool = True,
) -> plt.Figure:
    """Bivariate scatter plot comparing two numerical variables with optional category hue."""
    work_df = _filtered_height_series(df, x_col, exclude_height_anomaly)
    work_df = _filtered_height_series(work_df, y_col, exclude_height_anomaly)

    cols = [x_col, y_col] + ([hue_col] if hue_col and hue_col in work_df.columns else [])
    plot_df = work_df[cols].dropna(subset=[x_col, y_col])

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    sns.scatterplot(
        data=plot_df,
        x=x_col,
        y=y_col,
        hue=hue_col if (hue_col and hue_col in plot_df.columns) else None,
        alpha=0.75,
        s=55,
        ax=ax,
    )
    if len(plot_df) >= 3:
        sns.regplot(
            data=plot_df,
            x=x_col,
            y=y_col,
            scatter=False,
            color="#111827",
            line_kws={"linestyle": "--", "linewidth": 1.8},
            ax=ax,
        )
        # Add an explicit legend entry for the linear trend line
        ax.plot([], [], color="#111827", linestyle="--", linewidth=1.8, label="Linear Trend")

    corr_val = plot_df[[x_col, y_col]].corr().iloc[0, 1]
    ax.set_title(f"{_label(y_col)} vs. {_label(x_col)} (r = {corr_val:.2f})")
    ax.set_xlabel(_label(x_col))
    ax.set_ylabel(_label(y_col))
    ax.legend(title=_label(hue_col) if hue_col else None, loc="best", frameon=True)
    fig.tight_layout()
    return fig


def plot_bivariate_boxplot(
    df: pd.DataFrame,
    cat_col: str = "Type",
    num_col: str = "Speed_mph",
    top_n: int = 6,
    exclude_height_anomaly: bool = True,
) -> plt.Figure:
    """Bivariate box plot comparing a numerical variable across top categories."""
    work_df = _filtered_height_series(df, num_col, exclude_height_anomaly)
    top_cats = work_df[cat_col].value_counts().head(top_n).index.tolist()
    plot_df = work_df[work_df[cat_col].isin(top_cats)].dropna(subset=[num_col])

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    sns.boxplot(
        data=plot_df,
        x=cat_col,
        y=num_col,
        order=top_cats,
        hue=cat_col,
        palette="Set2",
        legend=False,
        ax=ax,
    )
    ax.set_title(f"{_label(num_col)} Comparison by {_label(cat_col)}")
    ax.set_xlabel(_label(cat_col))
    ax.set_ylabel(_label(num_col))
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    return fig


def plot_grouped_bar_type_metrics(
    df: pd.DataFrame,
    exclude_height_anomaly: bool = True,
) -> plt.Figure:
    """
    Grouped bar chart comparing Mean, Median, and Max Speed (mph) across Coaster Types
    so all bars share a consistent unit (mph).
    """
    _ = exclude_height_anomaly  # Kept for signature compatibility with app.py
    summary = (
        df.groupby("Type")["Speed_mph"]
        .agg(Mean="mean", Median="median", Max="max")
        .reset_index()
        .melt(id_vars="Type", var_name="Statistic", value_name="Speed_mph")
    )

    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    sns.barplot(
        data=summary,
        x="Type",
        y="Speed_mph",
        hue="Statistic",
        palette=["#60A5FA", "#2563EB", "#1E3A8A"],
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3, fontsize=9)

    ax.set_title("Mean, Median & Max Speed (mph) by Roller Coaster Type")
    ax.set_xlabel("Track Material (Type)")
    ax.set_ylabel("Speed (mph)")
    ax.set_ylim(0, summary["Speed_mph"].max() * 1.15)
    ax.legend(title="Speed Statistic", frameon=True)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame,
    method: str = "pearson",
    exclude_height_anomaly: bool = True,
) -> plt.Figure:
    """Annotated correlation heatmap for numerical engineering variables."""
    corr = compute_correlation_matrix(
        df,
        method=method,
        exclude_height_anomaly=exclude_height_anomaly,
    )
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.6,
        square=True,
        ax=ax,
    )
    suffix = " (Excl. 3,937 ft Anomaly)" if exclude_height_anomaly else " (Including All Outliers)"
    ax.set_title(f"{method.title()} Correlation Matrix{suffix}")
    fig.tight_layout()
    return fig


def plot_pairplot(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    hue: str = "Type",
    exclude_height_anomaly: bool = True,
) -> plt.Figure:
    """Multivariate pair plot across key numerical variables colored by coaster type."""
    cols = columns or ["Year_Introduced", "Speed_mph", "Height_ft", "Inversions", "Gforce"]
    work_df = _filtered_height_series(df, "Height_ft", exclude_height_anomaly)
    valid_cols = [c for c in cols if c in work_df.columns]
    plot_df = work_df[valid_cols + [hue]].dropna(subset=["Speed_mph"])

    pair_grid = sns.pairplot(
        plot_df,
        vars=valid_cols,
        hue=hue,
        diag_kind="kde",
        plot_kws={"alpha": 0.65, "s": 30},
        corner=True,
    )
    pair_grid.figure.suptitle("Multivariate Pair Plot of Roller Coaster Features by Type", y=1.02)
    return pair_grid.figure


def plot_decade_trends(df: pd.DataFrame) -> plt.Figure:
    """Dual-panel chart showing coaster introductions and average speed by decade."""
    trends = get_yearly_trends(df)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    sns.barplot(data=trends, x="Decade", y="Coasters_Introduced", color="#3B82F6", ax=ax1)
    for container in ax1.containers:
        ax1.bar_label(container, padding=2, fontsize=8)
    ax1.set_title("Coasters Introduced per Decade")
    ax1.set_xlabel("Decade")
    ax1.set_ylabel("Number of Coasters")
    ax1.set_ylim(0, trends["Coasters_Introduced"].max() * 1.12)
    plt.setp(ax1.get_xticklabels(), rotation=45, ha="right")

    sns.lineplot(
        data=trends.dropna(subset=["Avg_Speed_mph"]),
        x="Decade",
        y="Avg_Speed_mph",
        marker="o",
        color="#EF4444",
        linewidth=2.2,
        ax=ax2,
    )
    ax2.set_title("Average Roller Coaster Speed by Decade")
    ax2.set_xlabel("Decade")
    ax2.set_ylabel("Average Speed (mph)")
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    return fig


def plot_top_parks_bar(df: pd.DataFrame, min_coasters: int = 10, top_n: int = 10) -> plt.Figure:
    """Horizontal bar chart of top park locations by average coaster speed."""
    parks = get_top_parks_by_speed(df, min_coasters=min_coasters, top_n=top_n)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    if parks.empty:
        ax.text(0.5, 0.5, "No locations meet the filter criteria.", ha="center", va="center")
        ax.set_axis_off()
        return fig

    sns.barplot(
        data=parks,
        y="Location",
        x="Mean_Speed_mph",
        hue="Location",
        palette="magma",
        legend=False,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f mph", padding=4, fontsize=9)

    ax.set_title(f"Top {len(parks)} Parks by Average Coaster Speed (Min {min_coasters} Coasters)")
    ax.set_xlabel("Average Speed (mph)")
    ax.set_ylabel("Park Location")
    ax.set_xlim(0, parks["Mean_Speed_mph"].max() * 1.16)
    fig.tight_layout()
    return fig


def plot_top_manufacturers_bar(df: pd.DataFrame, top_n: int = 10) -> plt.Figure:
    """Horizontal bar chart of top manufacturers by coaster count."""
    mfrs = get_top_manufacturers(df, top_n=top_n)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    if mfrs.empty:
        ax.text(0.5, 0.5, "No manufacturer data available.", ha="center", va="center")
        ax.set_axis_off()
        return fig

    sns.barplot(
        data=mfrs,
        y="Manufacturer",
        x="Coaster_Count",
        hue="Manufacturer",
        palette="crest",
        legend=False,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, padding=4, fontsize=9)

    ax.set_title(f"Top {len(mfrs)} Roller Coaster Manufacturers by Coaster Count")
    ax.set_xlabel("Number of Unique Coasters")
    ax.set_ylabel("Manufacturer")
    ax.set_xlim(0, mfrs["Coaster_Count"].max() * 1.12)
    fig.tight_layout()
    return fig


def save_all_report_figures(output_dir: Optional[Path] = None) -> List[Path]:
    """Generate and save all core EDA charts as PNG files for the report and README."""
    target_dir = Path(output_dir) if output_dir else (Path(__file__).resolve().parent / "reports" / "figures")
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset()
    clean_df = prepare_clean_dataset(raw_df)

    charts = {
        "01_speed_distribution.png": plot_histogram_kde(clean_df, "Speed_mph"),
        "02_speed_boxplot.png": plot_univariate_boxplot(clean_df, "Speed_mph"),
        "03_coaster_type_pie.png": plot_type_pie_chart(clean_df),
        "04_top_manufacturers.png": plot_top_manufacturers_bar(clean_df, top_n=10),
        "05_speed_vs_height_scatter.png": plot_scatter(clean_df, "Height_ft", "Speed_mph", "Type", True),
        "06_speed_by_type_boxplot.png": plot_bivariate_boxplot(clean_df, "Type", "Speed_mph"),
        "07_grouped_type_metrics.png": plot_grouped_bar_type_metrics(clean_df, True),
        "08_correlation_heatmap.png": plot_correlation_heatmap(clean_df, "pearson", True),
        "09_pairplot.png": plot_pairplot(clean_df, ["Year_Introduced", "Speed_mph", "Height_ft", "Inversions"], "Type", True),
        "10_decade_trends.png": plot_decade_trends(clean_df),
        "11_top_parks_by_speed.png": plot_top_parks_bar(clean_df, min_coasters=10, top_n=10),
    }

    saved_paths: List[Path] = []
    for filename, fig in charts.items():
        out_path = target_dir / filename
        fig.savefig(out_path, bbox_inches="tight", dpi=130)
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths


if __name__ == "__main__":
    paths = save_all_report_figures()
    print(f"Successfully generated {len(paths)} EDA figures:")
    for p in paths:
        print(f" - {p}")
