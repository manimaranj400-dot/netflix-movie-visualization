"""Interactive Netflix Movie & TV Show Analytics Dashboard (Streamlit).

Run locally with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import math
import os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "netflix_titles_cleaned.csv")
MODEL_RESULTS_PATH = os.path.join(BASE_DIR, "models", "model_results.json")
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "trained_weights.json")

st.set_page_config(
    page_title="Netflix Movies & TV Shows Dashboard",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Netflix-inspired dark theme CSS
st.markdown(
    """
    <style>
    .stApp { background-color: #141414; color: #F5F5F5; }
    .metric-card {
        background: #1F1F1F;
        border: 1px solid #303030;
        border-left: 4px solid #E50914;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 10px;
    }
    .metric-label { color: #B3B3B3; font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px; }
    .metric-value { color: #FFFFFF; font-size: 30px; font-weight: 800; margin-top: 4px; }
    .metric-sub { color: #9CA3AF; font-size: 12px; margin-top: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_title(
    weights: dict,
    content_type: str,
    release_year: int,
    year_added: int,
    duration_num: float,
    genre_count: int,
    votes: int,
    popularity_score: float,
    primary_genre: str,
    primary_country: str,
    rating: str,
) -> tuple[float, float]:
    meta = weights["meta"]
    is_tv = 1.0 if content_type == "TV Show" else 0.0
    movie_dur = duration_num if is_tv == 0 else 0.0
    tv_seasons = duration_num if is_tv == 1 else 0.0
    content_age = max(0, year_added - release_year)
    log_votes = math.log1p(max(0, votes))

    x = [is_tv, release_year, year_added, movie_dur, tv_seasons, genre_count, content_age, log_votes, popularity_score]
    x += [1.0 if primary_genre == g else 0.0 for g in meta["top_genres"]]
    x += [1.0 if primary_country == c else 0.0 for c in meta["top_countries"]]
    x += [1.0 if rating == r else 0.0 for r in meta["top_ratings"]]

    x_arr = np.array(x, dtype=float)
    mean = np.array(weights["scaler_mean"], dtype=float)
    std = np.array(weights["scaler_std"], dtype=float)
    xs = (x_arr - mean) / std

    pred_score = float(np.clip(xs @ np.array(weights["ridge_weights"]) + weights["ridge_intercept"], 2.0, 9.8))
    logit = float(xs @ np.array(weights["logistic_weights"]) + weights["logistic_intercept"])
    hit_prob = 1.0 / (1.0 + math.exp(-max(-35, min(35, logit))))
    return pred_score, hit_prob


def main() -> None:
    df = load_data()
    model_results = load_json(MODEL_RESULTS_PATH)
    weights = load_json(WEIGHTS_PATH)

    st.markdown(
        "<h1 style='color:#E50914; margin-bottom:0;'>NETFLIX</h1>"
        "<h3 style='color:#F5F5F5; margin-top:0;'>Movies & TV Shows Visualization & Prediction Dashboard</h3>",
        unsafe_allow_html=True,
    )

    # Sidebar Filters
    st.sidebar.header("🎛️ Filter Catalog")
    selected_types = st.sidebar.multiselect("Content Type", ["Movie", "TV Show"], default=["Movie", "TV Show"])
    yr_min, yr_max = int(df["year_added"].min()), int(df["year_added"].max())
    year_range = st.sidebar.slider("Year Added to Netflix", yr_min, yr_max, (yr_min, yr_max))

    countries = sorted(df.loc[df["primary_country"] != "Unknown", "primary_country"].unique())
    selected_countries = st.sidebar.multiselect("Primary Country (Optional)", countries, default=[])

    genres = sorted(df["primary_genre"].unique())
    selected_genres = st.sidebar.multiselect("Primary Genre (Optional)", genres, default=[])

    ratings = sorted(df["rating"].unique())
    selected_ratings = st.sidebar.multiselect("Maturity Rating (Optional)", ratings, default=[])

    # Apply filters
    filt = df[df["type"].isin(selected_types) & df["year_added"].between(year_range[0], year_range[1])]
    if selected_countries:
        filt = filt[filt["primary_country"].isin(selected_countries)]
    if selected_genres:
        filt = filt[filt["primary_genre"].isin(selected_genres)]
    if selected_ratings:
        filt = filt[filt["rating"].isin(selected_ratings)]

    # KPI Row
    total = len(filt)
    movies_n = int((filt["type"] == "Movie").sum())
    tv_n = int((filt["type"] == "TV Show").sum())
    avg_score = float(filt["imdb_score"].mean()) if total > 0 else 0.0
    hit_rate = float(filt["is_hit"].mean() * 100) if total > 0 else 0.0
    top_country = filt.loc[filt["primary_country"] != "Unknown", "primary_country"].mode().iloc[0] if total > 0 else "N/A"

    k1, k2, k3, k4, k5 = st.columns(5)
    for col, lbl, val, sub in [
        (k1, "Total Titles", f"{total:,}", f"{len(df):,} in full catalog"),
        (k2, "Movies", f"{movies_n:,}", f"{movies_n / max(total, 1) * 100:.1f}% share"),
        (k3, "TV Shows", f"{tv_n:,}", f"{tv_n / max(total, 1) * 100:.1f}% share"),
        (k4, "Avg IMDb Score", f"{avg_score:.2f}", f"Hit rate (≥7.0): {hit_rate:.1f}%"),
        (k5, "Top Country", top_country, f"{filt['primary_genre'].nunique()} primary genres"),
    ]:
        col.markdown(
            f"<div class='metric-card'><div class='metric-label'>{lbl}</div>"
            f"<div class='metric-value'>{val}</div><div class='metric-sub'>{sub}</div></div>",
            unsafe_allow_html=True,
        )

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview & Trends", "🎭 Genres & Countries", "🤖 Prediction Models", "🔮 Live Predictor"])

    with tab1:
        c1, c2 = st.columns([1.4, 1])
        with c1:
            yearly = filt.groupby(["year_added", "type"]).size().reset_index(name="count")
            chart_yr = (
                alt.Chart(yearly)
                .mark_line(point=True, strokeWidth=3)
                .encode(
                    x=alt.X("year_added:O", title="Year Added"),
                    y=alt.Y("count:Q", title="Titles Added"),
                    color=alt.Color("type:N", scale=alt.Scale(domain=["Movie", "TV Show"], range=["#E50914", "#3B82F6"])),
                    tooltip=["year_added", "type", "count"],
                )
                .properties(height=340, title="Content Added Over Time")
            )
            st.altair_chart(chart_yr, width="stretch")
        with c2:
            rate_df = filt["rating"].value_counts().head(8).reset_index()
            rate_df.columns = ["rating", "count"]
            chart_r = (
                alt.Chart(rate_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("rating:N", sort="-y", title="Rating"),
                    y=alt.Y("count:Q", title="Count"),
                    color=alt.value("#E50914"),
                    tooltip=["rating", "count"],
                )
                .properties(height=340, title="Maturity Ratings Breakdown")
            )
            st.altair_chart(chart_r, width="stretch")

        m_only = filt[filt["type"] == "Movie"]
        if len(m_only) > 0:
            hist = (
                alt.Chart(m_only)
                .mark_bar(color="#E50914", opacity=0.85)
                .encode(
                    x=alt.X("duration_num:Q", bin=alt.Bin(maxbins=22), title="Movie Duration (min)"),
                    y=alt.Y("count()", title="Movies"),
                    tooltip=["count()"],
                )
                .properties(height=280, title="Movie Runtime Distribution")
            )
            st.altair_chart(hist, width="stretch")

    with tab2:
        g1, g2 = st.columns(2)
        with g1:
            g_counts = filt["primary_genre"].value_counts().head(12).reset_index()
            g_counts.columns = ["genre", "count"]
            st.altair_chart(
                alt.Chart(g_counts)
                .mark_bar(color="#E50914", cornerRadiusEnd=4)
                .encode(
                    y=alt.Y("genre:N", sort="-x", title=""),
                    x=alt.X("count:Q", title="Titles"),
                    tooltip=["genre", "count"],
                )
                .properties(height=380, title="Top 12 Primary Genres"),
                width="stretch",
            )
        with g2:
            c_counts = filt[filt["primary_country"] != "Unknown"]["primary_country"].value_counts().head(12).reset_index()
            c_counts.columns = ["country", "count"]
            st.altair_chart(
                alt.Chart(c_counts)
                .mark_bar(color="#3B82F6", cornerRadiusEnd=4)
                .encode(
                    y=alt.Y("country:N", sort="-x", title=""),
                    x=alt.X("count:Q", title="Titles"),
                    tooltip=["country", "count"],
                )
                .properties(height=380, title="Top 12 Countries"),
                width="stretch",
            )

        st.subheader("Filtered Catalog Preview")
        show_cols = ["title", "type", "primary_genre", "primary_country", "release_year", "rating", "duration", "imdb_score", "popularity_score"]
        st.dataframe(filt[show_cols].head(50), width="stretch")
        st.download_button(
            "⬇️ Download Filtered CSV",
            filt.to_csv(index=False).encode("utf-8"),
            file_name="netflix_filtered.csv",
            mime="text/csv",
        )

    with tab3:
        m1, m2 = st.columns(2)
        with m1:
            st.subheader("Regression Models (Predict IMDb Score)")
            st.dataframe(pd.DataFrame(model_results["regression"]), width="stretch")
        with m2:
            st.subheader("Classification Models (Hit >= 7.0)")
            cls_tbl = pd.DataFrame([
                {k: v for k, v in row.items() if k != "confusion_matrix"}
                for row in model_results["classification"]
            ])
            st.dataframe(cls_tbl, width="stretch")

        st.subheader("K-Means Content Segments (k = 5)")
        st.dataframe(pd.DataFrame(model_results["clusters"]), width="stretch")

        feat_df = pd.DataFrame(model_results["top_features"][:10])
        st.altair_chart(
            alt.Chart(feat_df)
            .mark_bar()
            .encode(
                y=alt.Y("feature:N", sort="-x", title=""),
                x=alt.X("weight:Q", title="Standardized Ridge Weight"),
                color=alt.condition(alt.datum.weight > 0, alt.value("#22C55E"), alt.value("#E50914")),
                tooltip=["feature", "weight"],
            )
            .properties(height=320, title="Top 10 Predictive Features"),
            width="stretch",
        )

    with tab4:
        st.subheader("Predict IMDb Score & Hit Probability for a New Title")
        p1, p2, p3 = st.columns(3)
        with p1:
            p_type = st.selectbox("Content Type", ["Movie", "TV Show"])
            p_genre = st.selectbox("Primary Genre", weights["meta"]["top_genres"])
            p_country = st.selectbox("Primary Country", weights["meta"]["top_countries"])
        with p2:
            p_rating = st.selectbox("Maturity Rating", weights["meta"]["top_ratings"])
            p_release = st.slider("Release Year", 1980, 2025, 2023)
            p_added = st.slider("Year Added", 2012, 2025, 2024)
        with p3:
            if p_type == "Movie":
                p_dur = st.slider("Runtime (minutes)", 45, 195, 112)
            else:
                p_dur = st.slider("Number of Seasons", 1, 10, 2)
            p_votes = st.number_input("Expected Votes", min_value=100, max_value=500000, value=12000, step=1000)
            p_pop = st.slider("Popularity Index (5–100)", 5.0, 100.0, 68.0)

        pred_score, hit_prob = predict_title(
            weights, p_type, p_release, max(p_added, p_release), p_dur, 2, p_votes, p_pop, p_genre, p_country, p_rating
        )
        verdict = "LIKELY HIT (≥ 7.0)" if hit_prob >= 0.5 else "BELOW HIT THRESHOLD (< 7.0)"
        v_color = "#22C55E" if hit_prob >= 0.5 else "#F59E0B"

        r1, r2, r3 = st.columns(3)
        r1.markdown(
            f"<div class='metric-card'><div class='metric-label'>Predicted IMDb Score</div>"
            f"<div class='metric-value'>{pred_score:.2f} / 10</div><div class='metric-sub'>Ridge Regression Model</div></div>",
            unsafe_allow_html=True,
        )
        r2.markdown(
            f"<div class='metric-card'><div class='metric-label'>Hit Probability</div>"
            f"<div class='metric-value'>{hit_prob * 100:.1f}%</div><div class='metric-sub'>Logistic Regression Classifier</div></div>",
            unsafe_allow_html=True,
        )
        r3.markdown(
            f"<div class='metric-card' style='border-left-color:{v_color};'><div class='metric-label'>Prediction Verdict</div>"
            f"<div class='metric-value' style='font-size:20px;color:{v_color};'>{verdict}</div>"
            f"<div class='metric-sub'>Threshold: 50% hit probability</div></div>",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
