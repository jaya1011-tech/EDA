# 🎢 Exploratory Data Analysis (EDA): Global Roller Coaster Database

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B.svg)](https://streamlit.io/)

A complete, beginner-friendly **Exploratory Data Analysis (EDA)** project built with **Python, Pandas, NumPy, Matplotlib, Seaborn, and Streamlit**. Inspired by Kaggle Grandmaster Rob Mulla's tutorial (*[Exploratory Data Analysis with Pandas Python](https://youtu.be/xi0vhXFPegw)*), this project cleans and analyzes a real-world dataset of **1,087 roller coaster records** (`990` unique coasters after deduplication) and presents the findings through a structured report, Jupyter notebook, and a 10-section interactive Streamlit web dashboard.

---

## 🎯 Project Objectives

- Load, inspect, and clean a real-world dataset using **Pandas** (handling duplicates, missing values, mixed units, and date parsing).
- Compute complete descriptive statistics (**mean, median, mode, standard deviation, min, max, IQR, and skewness**) for numerical and categorical variables.
- Perform **Univariate**, **Bivariate**, and **Multivariate** analyses using meaningful charts.
- Identify historical trends, leading manufacturers, fastest parks, and data anomalies/outliers.
- Present all insights interactively in a **Streamlit dashboard** and a structured **EDA Report**.

---

## 📊 Dataset Information

- **Dataset:** Global Roller Coaster Database (`dataset/dataset.csv`)
- **Original Source:** Scraped from Wikipedia and compiled by Rob Mulla on [Kaggle (`robikscube/rollercoaster-database`)](https://www.kaggle.com/datasets/robikscube/rollercoaster-database)
- **Raw CSV Mirror:** [`coaster_db.csv`](https://raw.githubusercontent.com/Simonatraj/roller-coaster-EDA/main/coaster_db.csv)
- **Dimensions:** `1,087` raw rows × `56` columns → `990` unique coasters × `15` cleaned columns
- **Why Selected:** Beginner-friendly yet realistic—contains both numerical engineering variables (`Speed_mph`, `Height_ft`, `Inversions`, `Gforce`, `Year_Introduced`) and categorical attributes (`Type`, `Manufacturer`, `Location`, `Status`), alongside real data-cleaning challenges.

---

## 🛠️ Technologies Used

- **Python** — Core programming language
- **Pandas & NumPy** — Data loading, cleaning, deduplication, unit conversion, and statistical analysis
- **Matplotlib & Seaborn** — Histograms, KDE plots, box plots, count plots, pie charts, scatter plots, correlation heatmaps, and pair plots
- **Streamlit** — Interactive multi-section web dashboard
- **Jupyter Notebook** — Step-by-step exploratory notebook (`notebooks/exploratory_analysis.ipynb`)

---

## ✨ Key Features

- **10-Section Interactive Streamlit Dashboard (`app.py`):**
  1. Project Overview
  2. Dataset Overview (Raw vs. Cleaned toggle, search, head/tail, schema)
  3. Statistical Summary (Mean, Median, Mode, Std Dev, Min/Max, IQR, Skewness)
  4. Univariate Analysis (Dynamic histograms/KDE, box plots, count plots, pie chart)
  5. Bivariate Analysis (Dynamic scatter plots, box plots, grouped bar charts)
  6. Multivariate Analysis (Interactive Seaborn pair plots)
  7. Correlation Heatmap (Pearson & Spearman with live outlier toggle)
  8. Pattern and Trend Analysis (Decade trends, top parks, top manufacturers, outliers)
  9. Key Findings
  10. Final Conclusion
- **Sidebar Filters:** Filter dynamically by Track Material (`Type`), `Year_Introduced` range, `Status`, and toggle the `3,937 ft` alpine coaster outlier ON/OFF.
- **Modular Codebase:** Clean separation between data/statistics (`eda_analysis.py`), charts (`visualizations.py`), and UI (`app.py`).

---

## 📁 Project Structure

```text
EDA_Project/
├── app.py                              # Interactive 10-section Streamlit dashboard
├── eda_analysis.py                     # Data loading, cleaning, stats, and findings logic
├── visualizations.py                   # Reusable Matplotlib & Seaborn visualization functions
├── dataset/
│   └── dataset.csv                     # Real-world Roller Coaster dataset (1,087 rows)
├── reports/
│   ├── EDA_Report.md                   # Complete 14-section structured EDA report
│   └── figures/                        # Generated PNG charts for report & README
├── notebooks/
│   └── exploratory_analysis.ipynb      # Step-by-step Jupyter Notebook walkthrough
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
└── .gitignore                          # Git ignore rules
```

---

## 💻 Installation & Execution Instructions

### 1. Clone or Open the Project Folder
```bash
cd EDA_Project
```

### 2. (Recommended) Create and Activate a Virtual Environment
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Core EDA Script & Generate Report Charts
```bash
python eda_analysis.py
python visualizations.py
```

### 5. Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```
Then open your browser at: `http://localhost:8501`

---

## 📸 Dashboard & Chart Previews

### 1. Speed Distribution (Histogram + KDE)
![Speed Distribution](reports/figures/01_speed_distribution.png)

### 2. Coaster Share by Track Material
![Coaster Type Share](reports/figures/03_coaster_type_pie.png)

### 3. Speed vs. Height Relationship (r = 0.86)
![Speed vs Height Scatter](reports/figures/05_speed_vs_height_scatter.png)

### 4. Mean, Median & Max Speed by Track Material
![Grouped Speed Metrics by Type](reports/figures/07_grouped_type_metrics.png)

### 5. Correlation Heatmap
![Correlation Heatmap](reports/figures/08_correlation_heatmap.png)

### 6. Historical Decade Trends
![Decade Trends](reports/figures/10_decade_trends.png)

### 7. Fastest Major Parks (Minimum 10 Coasters)
![Top Parks by Average Speed](reports/figures/11_top_parks_by_speed.png)

---

## 💡 Key Findings

- **Deduplication & Unit Unification:** Removing `97` duplicate rows left `990` unique coasters; unifying `ft` and `m` measurements yielded `880` height entries.
- **Outlier Impact Discovery:** A single entry (*Smoky Mountain Alpine Coaster* listed at `3,937 ft` track/elevation) drops the Height–Speed Pearson correlation from **`r = 0.86`** down to **`r = 0.30`**.
- **Material Dominance:** **Steel** coasters make up **73.54%** (`728` coasters) of the dataset and hold all top records (*Formula Rossa* at `149.1 mph`, *Kingda Ka* at `456.0 ft`, *The Smiler* with `14` inversions).
- **Historical Peak:** Coaster introductions peaked in the **2000s** (`263` new coasters), while average speeds continued rising through the 2010s (`53.32 mph`) and 2020s (`55.68 mph`).
- **Fastest Major Parks (Min 10 Coasters):** **Busch Gardens Williamsburg** (`58.32 mph` avg), **Cedar Point** (`57.83 mph` avg), and **Six Flags Magic Mountain** (`57.24 mph` avg).

---

## 🏁 Conclusion

This project demonstrates a complete, disciplined Exploratory Data Analysis workflow—from inspecting messy real-world Wikipedia records to uncovering physical correlations, historical booms, park benchmarks, and critical outliers—all delivered in both an analytical report and a live interactive Streamlit application.

---

## 🚀 GitHub Upload & Streamlit Cloud Deployment

### Upload to GitHub
1. Create a new public repository on [GitHub](https://github.com/new) (e.g., `roller-coaster-eda-project`).
2. Inside `EDA_Project`, run:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Complete Roller Coaster EDA project and Streamlit dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/roller-coaster-eda-project.git
   git push -u origin main
   ```

### Deploy Live on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **New app**.
3. Select your repository (`roller-coaster-eda-project`), branch (`main`), and main file path (`app.py`).
4. Click **Deploy!** — Streamlit Cloud will install `requirements.txt` and give you a public URL.
