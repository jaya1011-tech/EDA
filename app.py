"""
app.py
------
Interactive Exploratory Data Analysis (EDA) Dashboard built with Streamlit.

Run locally with:
    streamlit run app.py
"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import base64
from io import BytesIO

from eda_analysis import (
    compute_categorical_statistics,
    compute_correlation_matrix,
    compute_numerical_statistics,
    generate_key_findings,
    get_dataset_overview,
    get_notable_records_and_outliers,
    get_top_manufacturers,
    get_top_parks_by_speed,
    get_yearly_trends,
    load_raw_dataset,
    prepare_clean_dataset,
)
from visualizations import (
    plot_bivariate_boxplot,
    plot_correlation_heatmap,
    plot_countplot,
    plot_decade_trends,
    plot_grouped_bar_type_metrics,
    plot_histogram_kde,
    plot_pairplot,
    plot_scatter,
    plot_top_manufacturers_bar,
    plot_top_parks_bar,
    plot_type_pie_chart,
    plot_univariate_boxplot,
)

st.set_page_config(
    page_title="Roller Coaster EDA Dashboard",
    page_icon="🎢",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_data():
    """Load and cache both raw and cleaned datasets for responsive filtering."""
    raw_df = load_raw_dataset()
    clean_df = prepare_clean_dataset(raw_df)
    return raw_df, clean_df



def show_fig(fig: plt.Figure) -> None:
    """Display Matplotlib figures using embedded HTML."""

    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=150,
        bbox_inches="tight"
    )

    image_base64 = __import__("base64").b64encode(
    buffer.getvalue()
).decode("utf-8")

    st.markdown(
        f"""
        <img
            src="data:image/png;base64,{image_base64}"
            style="width:100%;height:auto;"
        />
        """,
        unsafe_allow_html=True
    )

    plt.close(fig)



raw_df, clean_df = load_data()
overview = get_dataset_overview(raw_df, clean_df)

# ==============================================================================
# SIDEBAR NAVIGATION & GLOBAL FILTERS
# ==============================================================================
st.sidebar.title("🎢 Roller Coaster EDA")
st.sidebar.caption("Interactive Data Exploration Dashboard")

SECTIONS = [
    "1. Project Overview",
    "2. Dataset Overview",
    "3. Statistical Summary",
    "4. Univariate Analysis",
    "5. Bivariate Analysis",
    "6. Multivariate Analysis",
    "7. Correlation Heatmap",
    "8. Pattern and Trend Analysis",
    "9. Key Findings",
    "10. Final Conclusion",
]
selected_section = st.sidebar.radio("Navigate Sections", SECTIONS)

st.sidebar.markdown("---")
st.sidebar.subheader("Interactive Filters")

all_types = sorted(clean_df["Type"].dropna().unique().tolist())
selected_types = st.sidebar.multiselect(
    "Track Material (Type)",
    options=all_types,
    default=all_types,
)

min_year = int(clean_df["Year_Introduced"].min())
max_year = int(clean_df["Year_Introduced"].max())
year_range = st.sidebar.slider(
    "Year Introduced Range",
    min_value=min_year,
    max_value=max_year,
    value=(min_year, max_year),
)

all_statuses = sorted(clean_df["Status_Clean"].dropna().unique().tolist())
selected_statuses = st.sidebar.multiselect(
    "Operating Status",
    options=all_statuses,
    default=all_statuses,
)

exclude_anomaly = st.sidebar.checkbox(
    "Exclude 3,937 ft Alpine Coaster Anomaly",
    value=True,
    help=(
        "Smoky Mountain Alpine Coaster records 3,937 ft (track/mountain elevation) "
        "rather than a vertical drop. Toggle this to compare raw vs. realistic height."
    ),
)

# Apply filters dynamically
filtered_df = clean_df[
    (clean_df["Type"].isin(selected_types))
    & (clean_df["Year_Introduced"].between(year_range[0], year_range[1]))
    & (clean_df["Status_Clean"].isin(selected_statuses))
].copy()

st.sidebar.markdown("---")
st.sidebar.metric("Filtered Coasters", f"{len(filtered_df):,} / {len(clean_df):,}")

if filtered_df.empty:
    st.warning("No roller coasters match the current filter selection. Please widen your sidebar filters.")
    st.stop()


# ==============================================================================
# 1. PROJECT OVERVIEW
# ==============================================================================
if selected_section == "1. Project Overview":
    st.title("🎢 Exploratory Data Analysis (EDA): Global Roller Coaster Database")
    st.markdown(
        """
        This project performs a complete, end-to-end **Exploratory Data Analysis (EDA)** on a real-world
        dataset of global roller coasters scraped from Wikipedia and popularized in Kaggle Grandmaster
        Rob Mulla's Pandas EDA tutorial.
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Raw Records", f"{overview['raw_rows']:,} rows × {overview['raw_cols']} cols")
    col2.metric("Unique Coasters (Cleaned)", f"{len(filtered_df):,}")
    col3.metric(
        "Average Speed",
        f"{filtered_df['Speed_mph'].mean():.1f} mph" if filtered_df["Speed_mph"].notna().any() else "N/A",
    )
    col4.metric(
        "Top Speed",
        f"{filtered_df['Speed_mph'].max():.1f} mph" if filtered_df["Speed_mph"].notna().any() else "N/A",
    )

    st.subheader("Project Objectives")
    st.markdown(
        """
        - **Understand Real-World Data Structure:** Inspect raw dimensions, mixed data types, missing values, and duplicate entries.
        - **Clean & Prepare Features:** Unify height units (`ft` and `m`) into `Height_ft`, parse opening dates, and deduplicate coaster names.
        - **Analyze Distributions & Relationships:** Explore individual features (univariate), feature pairs (bivariate), and multi-feature interactions (multivariate).
        - **Discover Real Insights & Outliers:** Identify historical booms, leading manufacturers, fastest parks, and data anomalies without confusing correlation with causation.
        """
    )

    st.subheader("Dataset Source & Selection Rationale")
    st.info(
        "**Original Source:** Rob Mulla's Roller Coaster Database (scraped from Wikipedia) on "
        "[Kaggle](https://www.kaggle.com/datasets/robikscube/rollercoaster-database) | "
        "**Reference Tutorial:** [Exploratory Data Analysis with Pandas Python](https://youtu.be/xi0vhXFPegw)\n\n"
        "**Why Selected:** It offers 1,087 real-world records with meaningful numerical variables (`Speed_mph`, `Height_ft`, `Inversions`, `Gforce`, `Year_Introduced`) "
        "and categorical variables (`Type`, `Manufacturer`, `Location`, `Status`), plus authentic data-cleaning challenges (duplicates, missing values, and extreme outliers)."
    )


# ==============================================================================
# 2. DATASET OVERVIEW
# ==============================================================================
elif selected_section == "2. Dataset Overview":
    st.title("📋 Dataset Overview & Data Understanding")

    view_mode = st.radio(
        "Select Dataset View",
        ["Cleaned & Deduplicated Dataset (990 × 15)", "Raw Dataset (1,087 × 56)"],
        horizontal=True,
    )
    display_df = filtered_df if view_mode.startswith("Cleaned") else raw_df

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{display_df.shape[0]:,}")
    c2.metric("Columns", f"{display_df.shape[1]:,}")
    c3.metric("Duplicates Removed", f"{overview['duplicates_removed']:,}")
    c4.metric("Total Missing Cells", f"{int(display_df.isna().sum().sum()):,}")

    st.subheader("Search & Preview Records")
    search_term = st.text_input("Filter by Coaster Name or Location (optional)", "")
    preview_df = display_df
    if search_term.strip():
        name_col = "Coaster_Name" if "Coaster_Name" in display_df.columns else "coaster_name"
        mask = (
            display_df[name_col].astype(str).str.contains(search_term, case=False, na=False)
            | display_df["Location"].astype(str).str.contains(search_term, case=False, na=False)
        )
        preview_df = display_df[mask]

    tab_head, tab_tail, tab_schema = st.tabs(["First 10 Records (head)", "Last 10 Records (tail)", "Column Types & Missing Values"])
    with tab_head:
        st.dataframe(preview_df.head(10), width="stretch")
    with tab_tail:
        st.dataframe(preview_df.tail(10), width="stretch")
    with tab_schema:
        schema_df = pd.DataFrame(
            {
                "Column": display_df.columns,
                "Data_Type": display_df.dtypes.astype(str).values,
                "Non_Null_Count": display_df.notna().sum().values,
                "Missing_Count": display_df.isna().sum().values,
                "Missing_%": (display_df.isna().mean().values * 100).round(2),
            }
        )
        st.dataframe(schema_df, width="stretch")


# ==============================================================================
# 3. STATISTICAL SUMMARY
# ==============================================================================
elif selected_section == "3. Statistical Summary":
    st.title("📊 Statistical Summary")
    st.markdown(
        "Descriptive statistics summarize the **center** (mean, median, mode), **spread** (standard deviation, IQR, min/max), and **shape** (skewness) of our variables."
    )

    st.subheader("Numerical Variables Summary")
    stat_df = filtered_df.copy()
    if exclude_anomaly:
        stat_df = stat_df[stat_df["Height_ft"].isna() | (stat_df["Height_ft"] < 500)]
    num_stats = compute_numerical_statistics(stat_df)
    st.dataframe(num_stats, width="stretch", hide_index=True)

    st.subheader("Categorical Variables Summary")
    cat_stats = compute_categorical_statistics(filtered_df)
    st.dataframe(cat_stats, width="stretch", hide_index=True)

    with st.expander("Beginner Guide: How to Read These Metrics"):
        st.markdown(
            """
            - **Mean vs. Median:** When Mean > Median (positive skewness, e.g., `Inversions` or `Height_ft`), a few high-value coasters pull the average upward.
            - **Mode:** The single most common value in the column (e.g., `50.0 mph` for speed, `0` inversions, `Steel` for track material).
            - **Standard Deviation & IQR:** Measure how spread out coaster specs are from typical values.
            """
        )


# ==============================================================================
# 4. UNIVARIATE ANALYSIS
# ==============================================================================
elif selected_section == "4. Univariate Analysis":
    st.title("🔎 Univariate Analysis (Single-Variable Exploration)")

    tab_num, tab_cat = st.tabs(["Numerical Features", "Categorical Features"])

    with tab_num:
        num_choice = st.selectbox(
            "Select Numerical Variable",
            ["Speed_mph", "Height_ft", "Year_Introduced", "Inversions", "Gforce"],
        )
        bins = st.slider("Histogram Bins", min_value=10, max_value=50, value=25)

        col_a, col_b = st.columns([2, 1])
        with col_a:
            show_fig(plot_histogram_kde(filtered_df, num_choice, bins=bins, exclude_height_anomaly=exclude_anomaly))
            show_fig(plot_univariate_boxplot(filtered_df, num_choice, exclude_height_anomaly=exclude_anomaly))
        with col_b:
            series = filtered_df[num_choice].dropna()
            if exclude_anomaly and num_choice == "Height_ft":
                series = series[series < 500]
            st.markdown(f"### Quick Stats: `{num_choice}`")
            st.metric("Mean", f"{series.mean():.2f}")
            st.metric("Median", f"{series.median():.2f}")
            st.metric("Mode", f"{series.mode().iloc[0]:.2f}" if not series.mode().empty else "N/A")
            st.metric("Std. Deviation", f"{series.std():.2f}")
            st.metric("Min / Max", f"{series.min():.1f} / {series.max():.1f}")

            observations = {
                "Speed_mph": "Most coasters cluster between 37 mph and 58 mph, with a right tail of extreme launch/hyper coasters reaching up to 149.1 mph.",
                "Height_ft": "Typical heights center around ~92 ft. Extreme strata coasters exceed 400 ft, while the un-filtered dataset contains a 3,937 ft alpine track anomaly.",
                "Year_Introduced": "Heavily left-skewed: coaster openings accelerated sharply after 1980 and peaked in the late 1990s and 2000s.",
                "Inversions": "More than half of coasters have 0 inversions; looping coasters typically feature 1 to 7 inversions (max 14 on The Smiler).",
                "Gforce": "Most rides stay comfortably around 3.4 to 4.5 G, with Flip Flap Railway (1895) standing out as an extreme 12.0 G historical outlier.",
            }
            st.info(f"**Observation:** {observations.get(num_choice, '')}")

    with tab_cat:
        cat_choice = st.selectbox(
            "Select Categorical Variable",
            ["Type", "Manufacturer", "Status_Clean", "Location"],
        )
        top_n = st.slider("Top N Categories to Display", min_value=3, max_value=15, value=10)

        col1, col2 = st.columns(2)
        with col1:
            show_fig(plot_countplot(filtered_df, cat_choice, top_n=top_n))
        with col2:
            show_fig(plot_type_pie_chart(filtered_df))
            st.info(
                "**Observation:** Steel coasters dominate modern theme parks (~73.5% overall), and Vekoma, B&M, and Intamin account for the largest share of named builds."
            )


# ==============================================================================
# 5. BIVARIATE ANALYSIS
# ==============================================================================
elif selected_section == "5. Bivariate Analysis":
    st.title("🔗 Bivariate Analysis (Relationships Between Two Variables)")

    col_x, col_y, col_hue = st.columns(3)
    num_options = ["Height_ft", "Speed_mph", "Year_Introduced", "Inversions", "Gforce"]
    x_var = col_x.selectbox("X-Axis (Numerical)", num_options, index=0)
    y_var = col_y.selectbox("Y-Axis (Numerical)", num_options, index=1)
    hue_var = col_hue.selectbox("Color Group (Hue)", ["Type", "Status_Clean", "None"], index=0)

    show_fig(
        plot_scatter(
            filtered_df,
            x_col=x_var,
            y_col=y_var,
            hue_col=None if hue_var == "None" else hue_var,
            exclude_height_anomaly=exclude_anomaly,
        )
    )

    st.markdown("---")
    st.subheader("Category vs. Numerical Comparison")
    c1, c2 = st.columns(2)
    cat_bi = c1.selectbox("Category Column", ["Type", "Status_Clean", "Manufacturer"], index=0)
    num_bi = c2.selectbox("Numerical Column", ["Speed_mph", "Height_ft", "Inversions", "Gforce"], index=0)

    col_left, col_right = st.columns(2)
    with col_left:
        show_fig(
            plot_bivariate_boxplot(
                filtered_df,
                cat_col=cat_bi,
                num_col=num_bi,
                top_n=6,
                exclude_height_anomaly=exclude_anomaly,
            )
        )
    with col_right:
        show_fig(plot_grouped_bar_type_metrics(filtered_df, exclude_height_anomaly=exclude_anomaly))

    st.info(
        "**Key Bivariate Insight:** Taller roller coasters reach dramatically higher top speeds (r = 0.86 when excluding the 3,937 ft alpine coaster anomaly). "
        "Steel coasters also achieve much higher maximum speeds and taller structures than wooden coasters."
    )


# ==============================================================================
# 6. MULTIVARIATE ANALYSIS
# ==============================================================================
elif selected_section == "6. Multivariate Analysis":
    st.title("🌐 Multivariate Analysis (Multiple Features Together)")
    st.markdown(
        "Multivariate analysis examines how **three or more variables** interact simultaneously across coaster types."
    )

    pair_cols = st.multiselect(
        "Select Features for Pair Plot",
        ["Year_Introduced", "Speed_mph", "Height_ft", "Inversions", "Gforce"],
        default=["Year_Introduced", "Speed_mph", "Height_ft", "Inversions"],
    )
    if len(pair_cols) < 2:
        st.warning("Please select at least 2 numerical columns for the pair plot.")
    else:
        show_fig(plot_pairplot(filtered_df, columns=pair_cols, hue="Type", exclude_height_anomaly=exclude_anomaly))

    st.warning(
        "**Correlation ≠ Causation:** Even when variables move together (e.g., newer coasters having more inversions or higher speeds correlating with G-force), "
        "correlation reflects statistical association—not direct cause-and-effect."
    )


# ==============================================================================
# 7. CORRELATION HEATMAP
# ==============================================================================
elif selected_section == "7. Correlation Heatmap":
    st.title("🔥 Correlation Analysis & Heatmap")

    corr_method = st.radio("Correlation Method", ["pearson", "spearman"], horizontal=True)
    col_map, col_tbl = st.columns([1.3, 1])

    with col_map:
        show_fig(
            plot_correlation_heatmap(
                filtered_df,
                method=corr_method,
                exclude_height_anomaly=exclude_anomaly,
            )
        )
    with col_tbl:
        st.subheader("Correlation Matrix Values")
        corr_df = compute_correlation_matrix(
            filtered_df,
            method=corr_method,
            exclude_height_anomaly=exclude_anomaly,
        )
        st.dataframe(corr_df, width="stretch")

        st.markdown(
            """
            **Interpreting Correlation Strength:**
            - **Strong (`|r| >= 0.70`):** `Height_ft` ↔ `Speed_mph` (`r ≈ 0.86` without the alpine outlier)
            - **Moderate (`0.40 <= |r| < 0.70`):** `Speed_mph` ↔ `Gforce` (`r ≈ 0.50`), `Height_ft` ↔ `Gforce` (`r ≈ 0.44`)
            - **Weak (`|r| < 0.30`):** `Year_Introduced` ↔ `Speed_mph` (`r ≈ 0.23`), `Year_Introduced` ↔ `Gforce` (`r ≈ -0.07`)
            """
        )


# ==============================================================================
# 8. PATTERN AND TREND ANALYSIS
# ==============================================================================
elif selected_section == "8. Pattern and Trend Analysis":
    st.title("📈 Pattern, Trend & Outlier Analysis")

    show_fig(plot_decade_trends(filtered_df))

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        min_park_coasters = st.slider("Minimum Coasters per Park", min_value=3, max_value=15, value=10)
        show_fig(plot_top_parks_bar(filtered_df, min_coasters=min_park_coasters, top_n=10))
    with col_p2:
        show_fig(plot_top_manufacturers_bar(filtered_df, top_n=10))

    st.subheader("Record Holders & Unusual Observations (Outliers)")
    records = get_notable_records_and_outliers(filtered_df)
    r_tab1, r_tab2, r_tab3, r_tab4 = st.tabs(["Fastest Coasters", "Tallest Coasters", "Most Inversions", "Data Anomalies / Outliers"])
    with r_tab1:
        st.dataframe(records["fastest"], width="stretch", hide_index=True)
    with r_tab2:
        st.dataframe(records["tallest"], width="stretch", hide_index=True)
    with r_tab3:
        st.dataframe(records["most_inversions"], width="stretch", hide_index=True)
    with r_tab4:
        st.dataframe(records["anomalies"], width="stretch", hide_index=True)
        st.caption(
            "Smoky Mountain Alpine Coaster (3,937 ft) reflects mountain track length/elevation, while Flip Flap Railway (12.0 G, 1895) was an early circular-loop prototype."
        )


# ==============================================================================
# 9. KEY FINDINGS
# ==============================================================================
elif selected_section == "9. Key Findings":
    st.title("💡 Key Analytical Findings")
    findings, metrics = generate_key_findings(filtered_df)

    m1, m2, m3 = st.columns(3)
    m1.metric("Height ↔ Speed (Raw)", f"r = {metrics['corr_height_speed_raw']:.2f}")
    m2.metric("Height ↔ Speed (Realistic < 500 ft)", f"r = {metrics['corr_height_speed_clean']:.2f}")
    m3.metric("Speed ↔ G-force", f"r = {metrics['corr_speed_gforce']:.2f}")

    for idx, finding in enumerate(findings, start=1):
        st.success(f"**{idx}.** {finding}")

    st.subheader("Top Parks Leaderboard (Minimum 10 Coasters)")
    st.dataframe(get_top_parks_by_speed(filtered_df, min_coasters=10), width="stretch", hide_index=True)

    st.subheader("Top Manufacturers Summary")
    st.dataframe(get_top_manufacturers(filtered_df, top_n=10), width="stretch", hide_index=True)


# ==============================================================================
# 10. FINAL CONCLUSION
# ==============================================================================
elif selected_section == "10. Final Conclusion":
    st.title("🏁 Final Conclusion")
    st.markdown(
        """
        ### What This Exploratory Data Analysis Demonstrated

        1. **Real-World Data Requires Careful Cleaning:**
           Starting from 1,087 raw rows and 56 columns scraped from Wikipedia, deduplication removed 97 repeated entries
           (leaving 990 unique roller coasters), and unifying metric and imperial heights unlocked clean analysis across 880 height records.

        2. **Outliers Can Hide Strong Physical Relationships:**
           One single alpine coaster entry (*Smoky Mountain Alpine Coaster* at 3,937 ft) masked the strong relationship
           between roller coaster height and speed (`r = 0.30` raw vs. `r = 0.86` realistic). Always inspect extreme values before drawing conclusions.

        3. **Engineering & Industry Evolution:**
           - **Steel technology** dominates (73.5% of coasters) and enables extreme speeds (up to 149.1 mph) and inversions (up to 14).
           - **The 2000s boom** saw 263 new roller coasters introduced—more than any other decade in the dataset.
           - **Park leaders** like Busch Gardens Williamsburg, Cedar Point, and Six Flags Magic Mountain maintain the highest average coaster speeds among major parks.

        4. **Analytical Discipline (Correlation vs. Causation):**
           While `Height_ft` strongly correlates with `Speed_mph` (`r = 0.86`) due to gravity-driven potential-to-kinetic energy conversion,
           other correlations (such as `Speed_mph` and `Gforce` at `r = 0.50`) are influenced by track geometry, launch systems, and turn radii.
        """
    )
    st.balloons()
