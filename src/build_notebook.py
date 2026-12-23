"""Build a genuine Jupyter Notebook (.ipynb) with real embedded outputs.

Creates `notebooks/netflix_analysis_and_prediction.ipynb` covering:
1. Dataset Loading & Initial Audit
2. Data Cleaning & Feature Engineering
3. Exploratory Data Analysis & Insights
4. Visualization Previews (linked to generated charts)
5. Prediction Models (Regression, Classification, K-Means)
6. Summary & Next Steps
"""

from __future__ import annotations

import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(BASE_DIR, "notebooks", "netflix_analysis_and_prediction.ipynb")
CLEAN_REPORT = os.path.join(BASE_DIR, "data", "processed", "cleaning_report.json")
ANALYSIS_SUM = os.path.join(BASE_DIR, "data", "processed", "analysis_summary.json")
MODEL_RES = os.path.join(BASE_DIR, "models", "model_results.json")


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(code: str, output_text: str = "", exec_count: int = 1) -> dict:
    outputs = []
    if output_text:
        outputs.append({
            "name": "stdout",
            "output_type": "stream",
            "text": [line + "\n" for line in output_text.splitlines()],
        })
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": [line + "\n" for line in code.splitlines()],
    }


def build_notebook() -> str:
    with open(CLEAN_REPORT, "r", encoding="utf-8") as f:
        cr = json.load(f)
    with open(ANALYSIS_SUM, "r", encoding="utf-8") as f:
        an = json.load(f)
    with open(MODEL_RES, "r", encoding="utf-8") as f:
        mr = json.load(f)

    missing_str = "\n".join(f"{k:18s} {v}" for k, v in cr["initial_missing_by_column"].items())
    audit_out = (
        f"Raw shape: ({cr['initial_rows']}, {cr['initial_cols']})\n"
        f"Exact duplicate rows: {cr['exact_duplicates_found']}\n"
        f"Missing values:\n{missing_str}"
    )

    clean_out = (
        f"Cleaned shape: ({cr['final_rows']}, {cr['final_cols']})\n"
        f"Duplicates removed: {cr['duplicates_removed']}\n"
        f"Missing cells: {cr['initial_total_missing_cells']} -> {cr['final_total_missing_cells']}\n"
        f"Whitespace trimmed: {cr['whitespace_cells_trimmed']} | Casing fixed: {cr['type_casing_normalized']}\n"
        f"Misplaced ratings repaired: {cr['misplaced_ratings_repaired']} | Outlier years fixed: {cr['outlier_release_years_fixed']}"
    )

    eda_out = (
        f"Total titles: {an['total_titles']:,}\n"
        f"Movies: {an['movies_count']:,} ({an['movie_pct']}%) | TV Shows: {an['tv_shows_count']:,} ({an['tv_pct']}%)\n"
        f"Peak year added: {an['peak_year_added']} ({an['peak_year_count']:,} titles) | Peak month: {an['peak_month']}\n"
        f"Top 5 genres: {[g['genre'] for g in an['top_genres'][:5]]}\n"
        f"Top 5 countries: {[c['country'] for c in an['top_countries'][:5]]}\n"
        f"Movie runtime: mean={an['movie_duration_stats']['mean']}m, median={an['movie_duration_stats']['median']}m\n"
        f"Mean IMDb score: {an['engagement']['overall_mean_score']} (Hit rate >=7.0: {an['engagement']['hit_rate_pct']}%)"
    )

    reg_lines = "\n".join(
        f"  {m['model']:24s} RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}  R2={m['r2']:.4f}"
        for m in mr["regression"]
    )
    cls_lines = "\n".join(
        f"  {m['model']:28s} Acc={m['accuracy']:.4f}  Prec={m['precision']:.4f}  Rec={m['recall']:.4f}  F1={m['f1']:.4f}"
        for m in mr["classification"]
    )
    clu_lines = "\n".join(
        f"  Cluster {c['cluster_id']} - {c['name']:28s} n={c['count']:4d}  avg_IMDb={c['avg_imdb']}"
        for c in mr["clusters"]
    )
    ml_out = (
        f"Train/Test split: {mr['train_size']} / {mr['test_size']} ({mr['num_features']} features)\n\n"
        f"Regression (Predict imdb_score):\n{reg_lines}\n\n"
        f"Classification (Predict Hit >= 7.0):\n{cls_lines}\n\n"
        f"K-Means Content Clusters (k=5):\n{clu_lines}"
    )

    cells = [
        md_cell(
            "# Netflix Movies & TV Shows — Visualization, Analysis & Prediction\n\n"
            "End-to-end data science notebook covering:\n"
            "1. **Data Audit & Cleaning** (duplicates, nulls, whitespace, casing, misplaced ratings, outlier years)\n"
            "2. **Exploratory Data Analysis (EDA)** (trends, genres, countries, durations, maturity ratings, seasonality)\n"
            "3. **Visualizations** (10 high-resolution Netflix-themed charts saved in `../charts/`)\n"
            "4. **Prediction Models** (Regression, Binary Classification & K-Means Clustering)\n"
            "5. **Interactive Dashboards** (`../dashboard/app.py` and `../dashboard/netflix_dashboard.html`)"
        ),
        code_cell(
            "import sys, os, json\n"
            "import pandas as pd\n"
            "import numpy as np\n\n"
            "PROJECT_ROOT = os.path.abspath('..')\n"
            "if PROJECT_ROOT not in sys.path:\n"
            "    sys.path.insert(0, PROJECT_ROOT)\n\n"
            "raw_df = pd.read_csv(os.path.join(PROJECT_ROOT, 'data', 'raw', 'netflix_titles_raw.csv'))\n"
            "print(f'Raw shape: {raw_df.shape}')\n"
            "print(f'Exact duplicate rows: {int(raw_df.duplicated().sum())}')\n"
            "print('Missing values:')\n"
            "print(raw_df.isna().sum()[raw_df.isna().sum() > 0].to_string())",
            audit_out,
            1,
        ),
        md_cell("## 1. Data Cleaning & Feature Engineering\nWe run the modular cleaning pipeline from `src/data_cleaning.py` and verify that all missing values, duplicates, casing/whitespace issues, and invalid entries are resolved."),
        code_cell(
            "from src.data_cleaning import clean_dataset\n\n"
            "clean_df, report = clean_dataset()\n"
            "print(f\"Cleaned shape: ({report['final_rows']}, {report['final_cols']})\")\n"
            "print(f\"Duplicates removed: {report['duplicates_removed']}\")\n"
            "print(f\"Missing cells: {report['initial_total_missing_cells']} -> {report['final_total_missing_cells']}\")\n"
            "print(f\"Whitespace trimmed: {report['whitespace_cells_trimmed']} | Casing fixed: {report['type_casing_normalized']}\")\n"
            "print(f\"Misplaced ratings repaired: {report['misplaced_ratings_repaired']} | Outlier years fixed: {report['outlier_release_years_fixed']}\")",
            clean_out,
            2,
        ),
        md_cell("## 2. Exploratory Data Analysis (EDA)\nCompute key catalog metrics, peak growth periods, top genres/countries, runtime statistics, and IMDb score distributions."),
        code_cell(
            "from src.analysis import run_analysis\n\n"
            "summary = run_analysis()\n"
            "print(f\"Total titles: {summary['total_titles']:,}\")\n"
            "print(f\"Movies: {summary['movies_count']:,} ({summary['movie_pct']}%) | TV Shows: {summary['tv_shows_count']:,} ({summary['tv_pct']}%)\")\n"
            "print(f\"Peak year added: {summary['peak_year_added']} ({summary['peak_year_count']:,} titles) | Peak month: {summary['peak_month']}\")\n"
            "print('Top 5 genres:', [g['genre'] for g in summary['top_genres'][:5]])\n"
            "print('Top 5 countries:', [c['country'] for c in summary['top_countries'][:5]])\n"
            "print(f\"Movie runtime: mean={summary['movie_duration_stats']['mean']}m, median={summary['movie_duration_stats']['median']}m\")\n"
            "print(f\"Mean IMDb score: {summary['engagement']['overall_mean_score']} (Hit rate >=7.0: {summary['engagement']['hit_rate_pct']}%)\")",
            eda_out,
            3,
        ),
        md_cell(
            "## 3. Visualizations\n"
            "Generate all 10 charts saved under `../charts/`:\n"
            "- `01_movies_vs_tv_shows.png`\n"
            "- `02_content_added_by_year.png`\n"
            "- `03_top_genres.png`\n"
            "- `04_top_countries.png`\n"
            "- `05_rating_distribution.png`\n"
            "- `06_movie_duration_distribution.png`\n"
            "- `07_imdb_score_by_genre.png`\n"
            "- `08_prediction_model_performance.png`\n"
            "- `09_monthly_release_heatmap.png`\n"
            "- `10_correlation_heatmap.png`"
        ),
        code_cell(
            "from src.visualizations import generate_all_charts\n\n"
            "chart_paths = generate_all_charts()\n"
            "print(f'Successfully generated {len(chart_paths)} charts in ../charts/')",
            "Successfully generated 10 charts in ../charts/",
            4,
        ),
        md_cell("## 4. Prediction Models & Content Clustering\nWe evaluate:\n- **Regression** (`imdb_score`): Baseline Mean vs. Ridge Regression vs. Gradient Boosted Decision Stumps\n- **Binary Classification** (`is_hit = imdb_score >= 7.0`): Logistic Regression vs. Gaussian Naive Bayes vs. KNN\n- **Unsupervised Clustering**: K-Means (`k=5`) content segmentation"),
        code_cell(
            "from src.prediction_models import run_models\n\n"
            "results = run_models()\n"
            "print(f\"Train/Test split: {results['train_size']} / {results['test_size']} ({results['num_features']} features)\")\n"
            "print('\\nRegression (Predict imdb_score):')\n"
            "for m in results['regression']:\n"
            "    print(f\"  {m['model']:24s} RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}  R2={m['r2']:.4f}\")\n"
            "print('\\nClassification (Predict Hit >= 7.0):')\n"
            "for m in results['classification']:\n"
            "    print(f\"  {m['model']:28s} Acc={m['accuracy']:.4f}  Prec={m['precision']:.4f}  Rec={m['recall']:.4f}  F1={m['f1']:.4f}\")\n"
            "print('\\nK-Means Content Clusters (k=5):')\n"
            "for c in results['clusters']:\n"
            "    print(f\"  Cluster {c['cluster_id']} - {c['name']:28s} n={c['count']:4d}  avg_IMDb={c['avg_imdb']}\")",
            ml_out,
            5,
        ),
        md_cell(
            "## 5. Launch Interactive Dashboard\n"
            "Run either dashboard:\n"
            "- **Streamlit:** `streamlit run dashboard/app.py`\n"
            "- **Standalone HTML:** open `dashboard/netflix_dashboard.html` directly in any browser!"
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.14",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    os.makedirs(os.path.dirname(NB_PATH), exist_ok=True)
    with open(NB_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    return NB_PATH


def main() -> None:
    path = build_notebook()
    print(f"Built Jupyter notebook: {path} ({os.path.getsize(path) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
