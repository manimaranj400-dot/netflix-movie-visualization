"""Data Cleaning & Feature Engineering Pipeline for Netflix Dataset.

Handles both the bundled synthetic dataset and the official public Kaggle
`shivamb/netflix-shows` (`netflix_titles.csv`) schema cleanly.

Steps performed:
1. Load raw CSV and record initial audit metrics.
2. Remove exact duplicate rows (and duplicate show_ids if any).
3. Trim whitespace and normalize casing across text columns.
4. Fix misplaced rating/duration values (real-world Kaggle quirk where a
   minute duration lands in the `rating` column).
5. Clamp/correct invalid outlier `release_year` values.
6. Handle missing values with sensible domain-aware imputation.
7. Parse dates and duration strings into typed numeric/date columns.
8. Engineer analysis & ML features (`primary_country`, `primary_genre`,
   `genre_count`, `rating_group`, `decade`, `content_age`, `is_hit`).
9. Save cleaned CSV and JSON cleaning report.
"""

from __future__ import annotations

import json
import os
import re
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "netflix_titles_raw.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "netflix_titles_cleaned.csv")
REPORT_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaning_report.json")

RATING_GROUPS = {
    "TV-Y": "Kids",
    "TV-Y7": "Older Kids",
    "TV-Y7-FV": "Older Kids",
    "TV-G": "Kids",
    "G": "Kids",
    "PG": "Older Kids",
    "TV-PG": "Older Kids",
    "PG-13": "Teens",
    "TV-14": "Teens",
    "R": "Adults",
    "TV-MA": "Adults",
    "NC-17": "Adults",
    "NR": "Adults",
    "UR": "Adults",
}

MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}


def clean_dataset(raw_path: str = RAW_PATH, clean_path: str = CLEAN_PATH, report_path: str = REPORT_PATH) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(raw_path, encoding="utf-8")

    initial_rows, initial_cols = df.shape
    initial_nulls = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    initial_total_nulls = int(df.isna().sum().sum())
    exact_duplicates = int(df.duplicated().sum())

    # Step 1: Drop exact duplicates
    df = df.drop_duplicates().copy()
    if "show_id" in df.columns:
        df = df.drop_duplicates(subset=["show_id"], keep="first").copy()
    rows_after_dedup = len(df)
    duplicates_removed = initial_rows - rows_after_dedup

    # Step 2: Trim whitespace & normalize text columns
    whitespace_fixed = 0
    str_cols = ["type", "title", "director", "cast", "country", "date_added", "rating", "duration", "listed_in", "description"]
    for col in str_cols:
        if col in df.columns:
            non_null = df[col].notna()
            original = df.loc[non_null, col].astype(str)
            cleaned = original.str.strip().str.replace(r"\s+", " ", regex=True)
            whitespace_fixed += int((original != cleaned).sum())
            df.loc[non_null, col] = cleaned

    # Normalize `type` casing ("movie" -> "Movie", "tv show" -> "TV Show")
    casing_fixed = 0
    if "type" in df.columns:
        before_type = df["type"].astype(str)
        type_map = {"movie": "Movie", "tv show": "TV Show"}
        df["type"] = df["type"].astype(str).apply(lambda x: type_map.get(x.lower(), x))
        casing_fixed = int((before_type != df["type"]).sum())

    # Step 3: Repair misplaced duration strings found inside `rating`
    misplaced_ratings_fixed = 0
    if "rating" in df.columns and "duration" in df.columns:
        rating_str = df["rating"].fillna("").astype(str)
        is_min_in_rating = rating_str.str.match(r"^\d+\s*(min|Season|Seasons)$", case=False)
        misplaced_ratings_fixed = int(is_min_in_rating.sum())
        if misplaced_ratings_fixed > 0:
            missing_dur = df["duration"].isna()
            move_mask = is_min_in_rating & missing_dur
            df.loc[move_mask, "duration"] = df.loc[move_mask, "rating"]
            df.loc[is_min_in_rating, "rating"] = np.nan

    # Step 4: Fix outlier release_year values (valid range: 1925 to 2026)
    outlier_years_fixed = 0
    if "release_year" in df.columns:
        df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")
        invalid_year_mask = df["release_year"].isna() | (df["release_year"] < 1925) | (df["release_year"] > 2026)
        outlier_years_fixed = int(invalid_year_mask.sum())
        median_year = int(df.loc[~invalid_year_mask, "release_year"].median())
        df.loc[invalid_year_mask, "release_year"] = median_year
        df["release_year"] = df["release_year"].astype(int)

    # Step 5: Parse `date_added`
    df["date_added_dt"] = pd.to_datetime(df["date_added"], format="mixed", errors="coerce")
    # Impute missing dates using mode date
    mode_date = df["date_added_dt"].mode().iloc[0]
    dates_imputed = int(df["date_added_dt"].isna().sum())
    df["date_added_dt"] = df["date_added_dt"].fillna(mode_date)
    df["date_added"] = df["date_added_dt"].dt.strftime("%Y-%m-%d")
    df["year_added"] = df["date_added_dt"].dt.year.astype(int)
    df["month_added"] = df["date_added_dt"].dt.month.astype(int)
    df["month_name"] = df["month_added"].map(MONTH_NAMES)

    # Step 6: Handle missing categorical columns
    df["director"] = df["director"].fillna("Unknown")
    df["cast"] = df["cast"].fillna("Not Listed")
    df["country"] = df["country"].fillna("Unknown")
    df["listed_in"] = df["listed_in"].fillna("Uncategorized")
    if "description" in df.columns:
        df["description"] = df["description"].fillna("No description available.")

    # Impute missing `rating` with the mode per content type
    for ctype in df["type"].unique():
        mask_type = df["type"] == ctype
        mode_rating = df.loc[mask_type & df["rating"].notna(), "rating"].mode()
        fill_val = mode_rating.iloc[0] if not mode_rating.empty else "TV-MA"
        df.loc[mask_type & df["rating"].isna(), "rating"] = fill_val

    # Step 7: Parse `duration` into numeric value + unit, impute missing by median per type
    def parse_dur(val):
        if pd.isna(val):
            return np.nan, None
        m = re.match(r"(\d+)\s*(min|Season|Seasons)", str(val).strip(), flags=re.IGNORECASE)
        if not m:
            return np.nan, None
        num = float(m.group(1))
        unit = "min" if m.group(2).lower() == "min" else "seasons"
        return num, unit

    parsed = df["duration"].apply(parse_dur)
    df["duration_num"] = parsed.apply(lambda t: t[0])
    df["duration_unit"] = parsed.apply(lambda t: t[1])

    for ctype, default_unit in [("Movie", "min"), ("TV Show", "seasons")]:
        mask_type = df["type"] == ctype
        med = df.loc[mask_type & df["duration_num"].notna(), "duration_num"].median()
        med = float(round(med)) if pd.notna(med) else (98.0 if default_unit == "min" else 1.0)
        missing_dur_mask = mask_type & df["duration_num"].isna()
        df.loc[missing_dur_mask, "duration_num"] = med
        df.loc[missing_dur_mask, "duration_unit"] = default_unit
        if default_unit == "min":
            df.loc[missing_dur_mask, "duration"] = f"{int(med)} min"
        else:
            label = "Season" if int(med) == 1 else "Seasons"
            df.loc[missing_dur_mask, "duration"] = f"{int(med)} {label}"

    df["duration_num"] = df["duration_num"].astype(float)
    df["duration_unit"] = df["duration_unit"].fillna(
        df["type"].map({"Movie": "min", "TV Show": "seasons"})
    )

    # Step 8: Engineer analysis features
    df["primary_country"] = df["country"].apply(lambda x: str(x).split(",")[0].strip())
    df["primary_genre"] = df["listed_in"].apply(lambda x: str(x).split(",")[0].strip())
    df["genre_count"] = df["listed_in"].apply(lambda x: len([g for g in str(x).split(",") if g.strip()]))
    df["rating_group"] = df["rating"].map(RATING_GROUPS).fillna("Adults")
    df["decade"] = ((df["release_year"] // 10) * 10).astype(str) + "s"
    df["content_age"] = (df["year_added"] - df["release_year"]).clip(lower=0).astype(int)

    # Step 9: Impute optional numeric engagement columns if present
    has_engagement = all(c in df.columns for c in ["imdb_score", "votes", "popularity_score"])
    if "imdb_score" in df.columns:
        df["imdb_score"] = pd.to_numeric(df["imdb_score"], errors="coerce")
        # Group median by (type, primary_genre), fallback to global median
        global_med = float(df["imdb_score"].median())
        genre_meds = df.groupby(["type", "primary_genre"])["imdb_score"].transform("median")
        df["imdb_score"] = df["imdb_score"].fillna(genre_meds).fillna(global_med).round(1)
        df["is_hit"] = (df["imdb_score"] >= 7.0).astype(int)

    if "votes" in df.columns:
        df["votes"] = pd.to_numeric(df["votes"], errors="coerce")
        df["votes"] = df["votes"].fillna(df["votes"].median()).round().astype(int)

    if "popularity_score" in df.columns:
        df["popularity_score"] = pd.to_numeric(df["popularity_score"], errors="coerce")
        global_pop_med = float(df["popularity_score"].median())
        type_pop_meds = df.groupby("type")["popularity_score"].transform("median")
        df["popularity_score"] = df["popularity_score"].fillna(type_pop_meds).fillna(global_pop_med).round(1)

    # Drop temporary helper column
    df = df.drop(columns=["date_added_dt"])

    # Sort deterministically by show_id numeric part when possible
    if "show_id" in df.columns and df["show_id"].astype(str).str.match(r"^s\d+$").all():
        df["_sort_id"] = df["show_id"].str[1:].astype(int)
        df = df.sort_values("_sort_id").drop(columns=["_sort_id"]).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    final_rows, final_cols = df.shape
    final_total_nulls = int(df.isna().sum().sum())

    # Save cleaned dataset
    os.makedirs(os.path.dirname(clean_path), exist_ok=True)
    df.to_csv(clean_path, index=False, encoding="utf-8")

    report = {
        "raw_file": os.path.basename(raw_path),
        "cleaned_file": os.path.basename(clean_path),
        "initial_rows": int(initial_rows),
        "initial_cols": int(initial_cols),
        "final_rows": int(final_rows),
        "final_cols": int(final_cols),
        "exact_duplicates_found": exact_duplicates,
        "duplicates_removed": int(duplicates_removed),
        "initial_missing_by_column": initial_nulls,
        "initial_total_missing_cells": initial_total_nulls,
        "final_total_missing_cells": final_total_nulls,
        "whitespace_cells_trimmed": whitespace_fixed,
        "type_casing_normalized": casing_fixed,
        "misplaced_ratings_repaired": misplaced_ratings_fixed,
        "outlier_release_years_fixed": outlier_years_fixed,
        "dates_imputed": dates_imputed,
        "has_engagement_columns": has_engagement,
        "engineered_columns": [
            "duration_num", "duration_unit", "year_added", "month_added",
            "month_name", "primary_country", "primary_genre", "genre_count",
            "rating_group", "decade", "content_age",
        ] + (["is_hit"] if "is_hit" in df.columns else []),
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return df, report


def main() -> None:
    df, report = clean_dataset()
    print("=== DATA CLEANING SUMMARY ===")
    print(f"Input shape          : {report['initial_rows']} rows x {report['initial_cols']} cols")
    print(f"Output shape         : {report['final_rows']} rows x {report['final_cols']} cols")
    print(f"Duplicates removed   : {report['duplicates_removed']}")
    print(f"Missing cells fixed  : {report['initial_total_missing_cells']} -> {report['final_total_missing_cells']}")
    print(f"Whitespace trimmed   : {report['whitespace_cells_trimmed']} cells")
    print(f"Type casing fixed    : {report['type_casing_normalized']} cells")
    print(f"Misplaced ratings    : {report['misplaced_ratings_repaired']} repaired")
    print(f"Outlier years fixed  : {report['outlier_release_years_fixed']} fixed")
    print(f"New engineered cols  : {len(report['engineered_columns'])}")
    print(f"Saved cleaned CSV to : {CLEAN_PATH}")


if __name__ == "__main__":
    main()
