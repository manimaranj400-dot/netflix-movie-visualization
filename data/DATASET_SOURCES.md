# Dataset Sources & Schema Guide

## 1. Included Dataset (Ready to Run Out of the Box)
This repository ships with a **synthetic sample dataset** modeled directly on the public Kaggle *Netflix Movies and TV Shows* schema, extended with optional engagement metrics (`imdb_score`, `votes`, `popularity_score`) to demonstrate regression, classification, and clustering models alongside EDA and visualization.

| File | Rows | Columns | Purpose |
|---|---:|---:|---|
| `data/raw/netflix_titles_raw.csv` | 3,050 | 15 | Raw dataset containing intentional missing values, duplicates, casing/whitespace issues, misplaced ratings, and outlier years |
| `data/processed/netflix_titles_cleaned.csv` | 3,000 | 27 | Cleaned, deduplicated, imputed, and feature-engineered dataset ready for visualization and ML |

> **Why synthetic for GitHub?** It avoids any redistribution/licensing issues on GitHub, runs 100% offline, reproduces deterministically (`seed=42`), and guarantees realistic data-cleaning test cases.

---

## 2. Recommended Public Sources (Drop-in Replacements)

You can replace `data/raw/netflix_titles_raw.csv` with any of these public datasets and re-run `python src/run_pipeline.py`:

1. **Kaggle — Netflix Movies and TV Shows (`shivamb/netflix-shows`)**
   - URL: https://www.kaggle.com/datasets/shivamb/netflix-shows
   - File: `netflix_titles.csv` (~8,800 titles, 12 columns)
   - Free Kaggle account required to download.

2. **Kaggle — Netflix TV Shows and Movies (with IMDb Scores)**
   - URL: https://www.kaggle.com/datasets/victorsoeiro/netflix-tv-shows-and-movies
   - Includes `imdb_score`, `imdb_votes`, and `tmdb_popularity`.

3. **Public CSV / Open Data Repositories**
   - **Data.gov / Govt Open Data** (film catalogs & cultural media datasets): https://catalog.data.gov
   - **TidyTuesday Public CSV Archive** (curated clean CSVs including Netflix titles, 2021-04-20): https://github.com/rfordatascience/tidytuesday/tree/master/data/2021/2021-04-20

> `src/data_cleaning.py` automatically detects whether optional columns (`imdb_score`, `votes`, `popularity_score`) are present, so the core cleaning, EDA, and chart pipeline works seamlessly on the official Kaggle `netflix_titles.csv` as well!

---

## 3. Column Dictionary (`netflix_titles_cleaned.csv`)

| Column | Type | Description |
|---|---|---|
| `show_id` | string | Unique identifier (`s1`–`s3000`) |
| `type` | string | `Movie` or `TV Show` |
| `title` | string | Title name (trimmed) |
| `director` | string | Director(s) (`Unknown` if missing) |
| `cast` | string | Cast members (`Not Listed` if missing) |
| `country` | string | Production country/countries (`Unknown` if missing) |
| `date_added` | date | Date added to Netflix (`YYYY-MM-DD`) |
| `release_year` | int | Original release year |
| `rating` | string | Content maturity rating (e.g., `TV-MA`, `PG-13`) |
| `duration` | string | Original duration string (e.g., `105 min`, `2 Seasons`) |
| `listed_in` | string | Comma-separated genre tags |
| `description` | string | Short synopsis |
| `imdb_score` | float | IMDb-style rating (2.8–9.5) |
| `votes` | int | User vote count |
| `popularity_score` | float | Composite popularity index (5.0–100.0) |
| `duration_num` | float | Numeric duration (minutes for Movies, seasons for TV Shows) |
| `duration_unit` | string | `min` or `seasons` |
| `year_added` | int | Year extracted from `date_added` |
| `month_added` | int | Month number (1–12) extracted from `date_added` |
| `month_name` | string | Short month name (`Jan`–`Dec`) |
| `decade` | string | Release decade bucket (e.g., `2010s`, `2020s`) |
| `primary_country` | string | First listed production country |
| `primary_genre` | string | First listed genre |
| `genre_count` | int | Number of genres assigned to the title |
| `rating_group` | string | Simplified audience tier (`Kids`, `Older Kids`, `Teens`, `Adults`) |
| `content_age` | int | Years between `release_year` and `year_added` |
| `is_hit` | int | Binary target (`1` if `imdb_score >= 7.0`, else `0`) |
