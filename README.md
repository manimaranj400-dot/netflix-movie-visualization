# Netflix Movies & TV Shows — Visualization, Analysis & Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Cleaning%20%26%20EDA-150458?logo=pandas)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end, beginner-friendly, **GitHub-ready Data Science project** exploring Netflix's Movies & TV Shows catalog with:

- **Data Cleaning & Feature Engineering** — deduplication, missing-value imputation, whitespace/casing normalization, misplaced-rating repair, outlier handling, and 12 engineered features
- **Exploratory Data Analysis (EDA)** — content trends, genres, producing countries, maturity ratings, runtime stats, seasonality, and correlations
- **10 Publication-Quality Visualizations** — high-resolution Netflix-themed PNG charts
- **Prediction Models** — IMDb score regression, "Hit" title binary classification, and K-Means content clustering (implemented cleanly in pure NumPy + Pandas!)
- **Interactive Dashboards** — both a **Streamlit app** (`dashboard/app.py`) and a **zero-server HTML dashboard** (`dashboard/netflix_dashboard.html`) with live prediction calculators

---

## Dashboard Preview

![Interactive Dashboard Overview](screenshots/02_dashboard_overview.png)

---

## Project Structure

```text
netflix-movie-visualization/
├── data/
│   ├── raw/
│   │   └── netflix_titles_raw.csv           # 3,050 raw rows (with injected dirty data)
│   ├── processed/
│   │   ├── netflix_titles_cleaned.csv       # 3,000 clean rows x 27 columns
│   │   ├── cleaning_report.json             # Exact before/after audit metrics
│   │   └── analysis_summary.json            # Structured EDA metrics & distributions
│   └── DATASET_SOURCES.md                   # Kaggle, Govt Open Data & Public CSV sources
├── notebooks/
│   └── netflix_analysis_and_prediction.ipynb # Complete Jupyter notebook with outputs
├── src/
│   ├── generate_dataset.py                  # Reproducible dataset generator (seed=42)
│   ├── data_cleaning.py                     # Cleaning & feature engineering pipeline
│   ├── analysis.py                          # EDA computations & markdown report writer
│   ├── prediction_models.py                 # Ridge, GBDT Stumps, Logistic, GNB, KNN, K-Means
│   ├── visualizations.py                    # Generates 10 high-res PNG charts
│   ├── build_dashboard_html.py              # Builds standalone HTML/SVG dashboard
│   ├── build_notebook.py                    # Generates notebook with live outputs
│   ├── capture_screenshots.py               # Captures dashboard & terminal screenshots
│   └── run_pipeline.py                      # One-command end-to-end runner
├── models/
│   ├── model_results.json                   # Evaluation metrics & clusters
│   ├── trained_weights.json                 # Weights used by live predictors
│   └── predictions_sample.csv               # Test-set predictions (600 titles)
├── dashboard/
│   ├── app.py                               # Interactive Streamlit dashboard
│   └── netflix_dashboard.html               # Standalone HTML dashboard (GitHub Pages ready!)
├── charts/                                  # 10 Netflix-themed PNG charts
├── screenshots/                             # Pipeline, audit, gallery & dashboard screenshots
├── docs/
│   ├── EDA_REPORT.md                        # Full exploratory analysis findings
│   ├── MODEL_CARD.md                        # ML methodology, metrics & limitations
│   └── GITHUB_UPLOAD_GUIDE.md               # Step-by-step GitHub upload guide
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Key Results Summary

### 1. Data Cleaning Audit
![Data Cleaning Before vs After](screenshots/03_cleaning_before_after.png)

### 2. Exploratory Analysis Highlights
- **Catalog Composition:** **2,007 Movies (66.9%)** vs. **993 TV Shows (33.1%)**
- **Peak Addition Year:** **2019** (**400 titles added**), with strongest seasonality in **December**
- **Top Genres (multi-label):** Comedies, Crime Movies, Sports Movies, Music & Musicals, Stand-Up Comedy
- **Top Countries:** United States, India, United Kingdom, South Korea, Japan
- **Movie Runtime:** Mean **95.3 min** (median **95.0 min**)
- **IMDb Score:** Overall mean **6.63** | Hit rate (`≥ 7.0`): **31.8%**

### 3. Prediction Models (80/20 Split • 33 Features)

| Task | Model | Key Metrics |
|---|---|---|
| Regression (`imdb_score`) | Baseline (Mean) | RMSE `0.6770` • MAE `0.5407` • R² `-0.0045` |
| Regression (`imdb_score`) | **Ridge Regression** | **RMSE `0.5051` • MAE `0.4036` • R² `0.4408`** |
| Regression (`imdb_score`) | Boosted Stumps (GBDT) | RMSE `0.5200` • MAE `0.4148` • R² `0.4075` |
| Classification (`is_hit ≥ 7.0`) | **Logistic Regression** | **Acc `0.7883` • Prec `0.6967` • Rec `0.4857` • F1 `0.5724`** |
| Classification (`is_hit ≥ 7.0`) | **Gaussian Naive Bayes** | Acc `0.7117` • Prec `0.5040` • **Rec `0.7143` • F1 `0.5910`** |
| Classification (`is_hit ≥ 7.0`) | KNN (`k=11`) | Acc `0.7617` • Prec `0.6311` • Rec `0.4400` • F1 `0.5185` |

See full details in [`docs/EDA_REPORT.md`](docs/EDA_REPORT.md) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

## Charts & Output Screenshots

![Charts Gallery](screenshots/04_charts_gallery.png)

<details>
<summary><b>View Terminal Pipeline Output Screenshot</b></summary>

![Pipeline Terminal Output](screenshots/01_pipeline_terminal_output.png)
</details>

All 10 individual charts are saved in [`charts/`](charts/):
1. `01_movies_vs_tv_shows.png`
2. `02_content_added_by_year.png`
3. `03_top_genres.png`
4. `04_top_countries.png`
5. `05_rating_distribution.png`
6. `06_movie_duration_distribution.png`
7. `07_imdb_score_by_genre.png`
8. `08_prediction_model_performance.png`
9. `09_monthly_release_heatmap.png`
10. `10_correlation_heatmap.png`

---

## Dataset Sources
This repository includes a reproducible synthetic sample dataset modeled directly on the official Kaggle Netflix schema so anyone can clone and run it immediately with zero logins or licensing issues. To use real public datasets instead:
- **Kaggle:** [Netflix Movies and TV Shows (`shivamb/netflix-shows`)](https://www.kaggle.com/datasets/shivamb/netflix-shows)
- **Kaggle (with IMDb scores):** [Netflix TV Shows and Movies (`victorsoeiro/netflix-tv-shows-and-movies`)](https://www.kaggle.com/datasets/victorsoeiro/netflix-tv-shows-and-movies)
- **Govt Open Data:** [Data.gov Catalog](https://catalog.data.gov)
- **Public CSV:** [TidyTuesday Netflix Titles](https://github.com/rfordatascience/tidytuesday/tree/master/data/2021/2021-04-20)

More details: [`data/DATASET_SOURCES.md`](data/DATASET_SOURCES.md).

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline (Cleaning → EDA → ML → Charts → Dashboard → Notebook)
```bash
python src/run_pipeline.py
```

### 3. Launch the Interactive Dashboard
- **Streamlit Dashboard:**
  ```bash
  streamlit run dashboard/app.py
  ```
- **Standalone HTML Dashboard:** Simply double-click `dashboard/netflix_dashboard.html` in your file explorer (works offline or on GitHub Pages!).

---

## Uploading to GitHub
Follow [`docs/GITHUB_UPLOAD_GUIDE.md`](docs/GITHUB_UPLOAD_GUIDE.md) for step-by-step instructions using the GitHub website, Git CLI, or GitHub Desktop.

## License
Released under the [MIT License](LICENSE).
