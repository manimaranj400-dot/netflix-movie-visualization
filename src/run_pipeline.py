"""Run the complete end-to-end Netflix Movie Visualization pipeline.

Usage:
    python src/run_pipeline.py
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import (
    generate_dataset,
    data_cleaning,
    analysis,
    prediction_models,
    visualizations,
    build_dashboard_html,
    build_notebook,
    capture_screenshots,
)


def main() -> None:
    print("=" * 64)
    print("  NETFLIX MOVIE VISUALIZATION — FULL END-TO-END PIPELINE")
    print("=" * 64)
    print("\n[1/7] Generating raw dataset...")
    generate_dataset.main()

    print("\n[2/7] Cleaning data & engineering features...")
    data_cleaning.main()

    print("\n[3/7] Running exploratory data analysis (EDA)...")
    analysis.main()

    print("\n[4/7] Training prediction models & K-Means clustering...")
    prediction_models.main()

    print("\n[5/7] Generating 10 PNG charts...")
    visualizations.main()

    print("\n[6/7] Building standalone HTML dashboard & Jupyter notebook...")
    build_dashboard_html.main()
    build_notebook.main()

    print("\n[7/7] Capturing output screenshots...")
    capture_screenshots.main()

    print("\n" + "=" * 64)
    print("  PIPELINE COMPLETE! Launch Streamlit dashboard with:")
    print("    streamlit run dashboard/app.py")
    print("  Or open dashboard/netflix_dashboard.html directly!")
    print("=" * 64)


if __name__ == "__main__":
    main()
