"""Generate a realistic Netflix Movies & TV Shows raw dataset (CSV).

The schema mirrors the popular public Kaggle dataset (shivamb/netflix-shows)
plus optional numeric engagement columns (`imdb_score`, `votes`,
`popularity_score`) to support regression, classification, and clustering.

Intentional data quality issues (missing values, duplicates, extra whitespace,
mixed casing, and a few malformed entries) are injected so that
`src/data_cleaning.py` demonstrates realistic data-cleaning steps.
"""

from __future__ import annotations

import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "raw", "netflix_titles_raw.csv")

# Weighted countries reflecting realistic Netflix global catalog shares
COUNTRIES = [
    ("United States", 0.36),
    ("India", 0.14),
    ("United Kingdom", 0.08),
    ("Japan", 0.05),
    ("South Korea", 0.05),
    ("Canada", 0.04),
    ("Spain", 0.04),
    ("France", 0.04),
    ("Germany", 0.03),
    ("Mexico", 0.03),
    ("Brazil", 0.03),
    ("Australia", 0.025),
    ("Turkey", 0.025),
    ("Nigeria", 0.02),
    ("Italy", 0.02),
    ("Thailand", 0.02),
]

MOVIE_GENRES = [
    "Dramas",
    "Comedies",
    "Action & Adventure",
    "Documentaries",
    "International Movies",
    "Thrillers",
    "Romantic Movies",
    "Horror Movies",
    "Sci-Fi & Fantasy",
    "Children & Family Movies",
    "Crime Movies",
    "Stand-Up Comedy",
    "Music & Musicals",
    "Sports Movies",
]

TV_GENRES = [
    "International TV Shows",
    "TV Dramas",
    "TV Comedies",
    "Crime TV Shows",
    "Docuseries",
    "Kids' TV",
    "Anime Series",
    "Romantic TV Shows",
    "Reality TV",
    "TV Action & Adventure",
    "TV Thrillers",
    "Science & Nature TV",
]

MOVIE_RATINGS = [
    ("TV-MA", 0.32),
    ("TV-14", 0.24),
    ("R", 0.14),
    ("PG-13", 0.11),
    ("TV-PG", 0.08),
    ("PG", 0.05),
    ("G", 0.03),
    ("TV-Y7", 0.03),
]

TV_RATINGS = [
    ("TV-MA", 0.38),
    ("TV-14", 0.27),
    ("TV-PG", 0.12),
    ("TV-Y7", 0.09),
    ("TV-Y", 0.08),
    ("TV-G", 0.06),
]

FIRST_NAMES = [
    "Aarav", "Elena", "Marcus", "Sora", "Camila", "Liam", "Priya", "Mateo",
    "Hannah", "Noah", "Mei", "Daniel", "Sofia", "Kenji", "Amara", "Lucas",
    "Nadia", "Ethan", "Yuna", "Gabriel", "Chloe", "Rohan", "Zara", "Victor",
    "Isabella", "Arjun", "Freya", "Diego", "Ananya", "Julian", "Min-Ji", "Omar",
    "Clara", "Leo", "Tessa", "Kiran", "Maya", "Sebastian", "Hana", "David",
]

LAST_NAMES = [
    "Sharma", "Reyes", "Bennett", "Takahashi", "Silva", "Carter", "Patel",
    "Morales", "Kim", "Okafor", "Dupont", "Muller", "Rossi", "Fernandez",
    "Iyer", "Novak", "Haddad", "Park", "Alvarez", "Brooks", "Sato", "Nair",
    "Kowalski", "Costa", "Lindqvist", "Torres", "Bhatt", "Mercer", "Tanaka",
    "Rivera", "Desai", "Weber", "Chavez", "Sinha", "Hayes", "Ferreira",
]

TITLE_ADJECTIVES = [
    "Silent", "Midnight", "Broken", "Last", "Golden", "Hidden", "Crimson",
    "Lost", "Wild", "Dark", "Electric", "Secret", "Bright", "Endless", "Fading",
    "Parallel", "Echoing", "Forgotten", "Rising", "Glass", "Velvet", "Shattered",
    "Silver", "Neon", "Distant", "Sacred", "Frozen", "Paper", "Brave", "Wandering",
    "Shadow", "Hollow", "Coastal", "Urban", "Eternal", "Digital", "Quiet", "Autumn",
]

TITLE_NOUNS = [
    "Horizon", "Signal", "Harbor", "Empire", "Promise", "Shadow", "Orbit",
    "Letter", "Street", "Garden", "Storm", "Echo", "Bridge", "Island", "Memory",
    "Voyage", "Code", "Crown", "Forest", "Truth", "River", "Mirror", "Canvas",
    "Compass", "Pulse", "Dream", "Labyrinth", "Summit", "Chronicle", "Melody",
    "Threshold", "Archive", "Journey", "Nightfall", "Spectrum", "Legacy", "Season",
]

TV_SUFFIXES = [
    "Chronicles", "Files", "Diaries", "Stories", "Tapes", "Academy", "Project",
    "Sessions", "Tales", "Network", "House", "Line", "Club", "Dispatch",
]

GENRE_SCORE_BOOST = {
    "Documentaries": 0.45,
    "Docuseries": 0.42,
    "Anime Series": 0.48,
    "Crime TV Shows": 0.35,
    "Dramas": 0.28,
    "TV Dramas": 0.30,
    "Science & Nature TV": 0.40,
    "Stand-Up Comedy": 0.15,
    "Sci-Fi & Fantasy": 0.20,
    "International Movies": 0.22,
    "International TV Shows": 0.25,
    "Thrillers": 0.12,
    "Action & Adventure": 0.05,
    "Comedies": 0.05,
    "TV Comedies": 0.08,
    "Horror Movies": -0.42,
    "Reality TV": -0.48,
    "Romantic Movies": -0.05,
    "Children & Family Movies": -0.10,
    "Kids' TV": -0.05,
}

DESCRIPTION_TEMPLATES = [
    "When an unexpected discovery reshapes a quiet town, a {role} must navigate {theme} before time runs out.",
    "An intimate look at {theme}, following lives intertwined across continents and generations.",
    "After years apart, two unlikely allies reunite to confront {theme} and rewrite their future.",
    "Set against a vibrant backdrop, this story explores ambition, loyalty, and {theme}.",
    "A gripping journey into {theme} where every choice carries lasting consequences.",
    "Filmmakers chronicle real voices uncovering hidden truths about {theme} in the modern world.",
]

ROLES = ["detective", "musician", "journalist", "scientist", "chef", "teacher", "pilot", "architect"]
THEMES = [
    "family secrets", "technological disruption", "second chances",
    "cultural identity", "justice and betrayal", "survival against the odds",
    "love and ambition", "community resilience",
]

MONTH_WEIGHTS = [0.075, 0.065, 0.075, 0.08, 0.075, 0.08, 0.095, 0.085, 0.08, 0.095, 0.09, 0.105]
MONTH_WEIGHTS = np.array(MONTH_WEIGHTS) / sum(MONTH_WEIGHTS)


def weighted_choice(pairs):
    items, weights = zip(*pairs)
    weights = np.array(weights, dtype=float)
    weights /= weights.sum()
    return str(np.random.choice(items, p=weights))


def random_person():
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"


def generate_title(content_type: str, used: set[str]) -> str:
    for _ in range(20):
        if content_type == "Movie":
            pattern = random.choice([
                lambda: f"The {random.choice(TITLE_ADJECTIVES)} {random.choice(TITLE_NOUNS)}",
                lambda: f"{random.choice(TITLE_ADJECTIVES)} {random.choice(TITLE_NOUNS)}",
                lambda: f"{random.choice(TITLE_NOUNS)} of {random.choice(TITLE_ADJECTIVES)} Skies",
                lambda: f"Beyond the {random.choice(TITLE_NOUNS)}",
            ])
        else:
            pattern = random.choice([
                lambda: f"The {random.choice(TITLE_NOUNS)} {random.choice(TV_SUFFIXES)}",
                lambda: f"{random.choice(TITLE_ADJECTIVES)} {random.choice(TV_SUFFIXES)}",
                lambda: f"{random.choice(TITLE_ADJECTIVES)} {random.choice(TITLE_NOUNS)}: Series",
            ])
        title = pattern()
        if title not in used:
            used.add(title)
            return title
    title = f"{random.choice(TITLE_ADJECTIVES)} {random.choice(TITLE_NOUNS)} {len(used) + 1}"
    used.add(title)
    return title


def build_dataset(n_unique: int = 3000, n_duplicates: int = 50) -> pd.DataFrame:
    rows = []
    used_titles: set[str] = set()

    # Year added distribution peaking around 2019-2023, extending to 2025
    add_years = list(range(2012, 2026))
    add_weights = np.array([0.008, 0.012, 0.02, 0.032, 0.055, 0.085, 0.11, 0.135, 0.125, 0.115, 0.095, 0.085, 0.070, 0.053])
    add_weights /= add_weights.sum()

    for idx in range(1, n_unique + 1):
        content_type = "Movie" if random.random() < 0.69 else "TV Show"
        title = generate_title(content_type, used_titles)
        primary_country = weighted_choice(COUNTRIES)

        # ~22% co-productions with a second country
        if random.random() < 0.22:
            second_country = weighted_choice(COUNTRIES)
            if second_country != primary_country:
                country = f"{primary_country}, {second_country}"
            else:
                country = primary_country
        else:
            country = primary_country

        year_added = int(np.random.choice(add_years, p=add_weights))
        month_added = int(np.random.choice(range(1, 13), p=MONTH_WEIGHTS))
        day_added = random.randint(1, 28)
        date_added_obj = datetime(year_added, month_added, day_added)
        date_added = date_added_obj.strftime("%B %d, %Y")

        # Release year usually 0-6 years before added year, with some classics
        if random.random() < 0.14:
            release_year = random.randint(1975, min(2009, year_added))
        else:
            lag = int(np.clip(np.random.exponential(2.2), 0, 12))
            release_year = max(1970, year_added - lag)

        if content_type == "Movie":
            n_genres = random.choice([1, 2, 2, 3])
            genres = random.sample(MOVIE_GENRES, k=n_genres)
            rating = weighted_choice(MOVIE_RATINGS)
            if "Stand-Up Comedy" in genres:
                duration_num = int(np.clip(np.random.normal(66, 12), 42, 95))
            elif "Documentaries" in genres:
                duration_num = int(np.clip(np.random.normal(88, 18), 45, 135))
            elif "Children & Family Movies" in genres:
                duration_num = int(np.clip(np.random.normal(92, 16), 55, 130))
            else:
                duration_num = int(np.clip(np.random.normal(106, 22), 62, 195))
            duration = f"{duration_num} min"
        else:
            n_genres = random.choice([1, 2, 2, 3])
            genres = random.sample(TV_GENRES, k=n_genres)
            rating = weighted_choice(TV_RATINGS)
            seasons = int(np.random.choice(
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                p=[0.52, 0.21, 0.11, 0.06, 0.035, 0.025, 0.015, 0.01, 0.008, 0.007],
            ))
            duration_num = seasons
            duration = f"{seasons} Season" if seasons == 1 else f"{seasons} Seasons"

        # Director & cast
        n_directors = 1 if random.random() < 0.88 else 2
        director = ", ".join(random_person() for _ in range(n_directors))
        n_cast = random.randint(3, 6)
        cast = ", ".join(random_person() for _ in range(n_cast))

        # Construct realistic IMDb-style score driven by learnable features + noise
        base_score = 6.25
        if content_type == "TV Show":
            base_score += 0.35
        genre_effect = sum(GENRE_SCORE_BOOST.get(g, 0.0) for g in genres) / len(genres)
        country_effect = {
            "Japan": 0.28, "South Korea": 0.30, "United Kingdom": 0.20,
            "France": 0.15, "Germany": 0.12, "Spain": 0.10, "Italy": 0.12,
            "United States": 0.05, "India": 0.08, "Nigeria": -0.15,
        }.get(primary_country, 0.0)
        rating_effect = {
            "TV-MA": 0.18, "R": 0.15, "TV-14": 0.08, "PG-13": 0.04,
            "TV-G": -0.10, "G": -0.08, "TV-Y": -0.18,
        }.get(rating, 0.0)

        if content_type == "Movie":
            duration_effect = 0.004 * (duration_num - 98)
            duration_effect = float(np.clip(duration_effect, -0.35, 0.45))
        else:
            duration_effect = 0.11 * min(duration_num - 1, 5)

        recency_effect = -0.012 * max(0, 2025 - release_year) if release_year >= 2005 else 0.18
        noise = np.random.normal(0, 0.58)
        imdb_score = round(float(np.clip(
            base_score + genre_effect + country_effect + rating_effect + duration_effect + recency_effect + noise,
            2.8, 9.5
        )), 1)

        # Votes and popularity correlated with score, recency, and US/India/UK/KR reach
        reach_bonus = 0.55 if primary_country in {"United States", "United Kingdom", "India", "South Korea", "Spain"} else 0.0
        log_votes = 7.4 + 0.55 * (imdb_score - 6.0) + reach_bonus + np.random.normal(0, 0.95)
        votes = int(np.clip(np.exp(log_votes), 120, 480000))
        popularity_score = round(float(np.clip(
            35 + 9.5 * (imdb_score - 5.5) + 6.0 * np.log10(votes) + np.random.normal(0, 8.5)
            + (6 if year_added >= 2021 else 0),
            5.0, 100.0
        )), 1)

        description = random.choice(DESCRIPTION_TEMPLATES).format(
            role=random.choice(ROLES),
            theme=random.choice(THEMES),
        )

        rows.append({
            "show_id": f"s{idx}",
            "type": content_type,
            "title": title,
            "director": director,
            "cast": cast,
            "country": country,
            "date_added": date_added,
            "release_year": release_year,
            "rating": rating,
            "duration": duration,
            "listed_in": ", ".join(genres),
            "description": description,
            "imdb_score": imdb_score,
            "votes": votes,
            "popularity_score": popularity_score,
        })

    df = pd.DataFrame(rows)

    # Inject realistic data quality issues for Data Cleaning demonstration
    n = len(df)

    # 1. Missing values mirroring real Kaggle netflix_titles.csv proportions
    df.loc[df.sample(frac=0.22, random_state=1).index, "director"] = np.nan
    df.loc[df.sample(frac=0.08, random_state=2).index, "cast"] = np.nan
    df.loc[df.sample(frac=0.09, random_state=3).index, "country"] = np.nan
    df.loc[df.sample(frac=0.015, random_state=4).index, "date_added"] = np.nan
    df.loc[df.sample(frac=0.012, random_state=5).index, "rating"] = np.nan
    df.loc[df.sample(frac=0.008, random_state=6).index, "duration"] = np.nan
    df.loc[df.sample(frac=0.035, random_state=7).index, "imdb_score"] = np.nan
    df.loc[df.sample(frac=0.025, random_state=8).index, "popularity_score"] = np.nan

    # 2. Extra whitespace & inconsistent casing
    ws_idx = df.sample(n=45, random_state=9).index
    df.loc[ws_idx, "title"] = "  " + df.loc[ws_idx, "title"].astype(str) + "  "
    date_ws_idx = df.sample(n=30, random_state=10).index
    mask_not_null = df.loc[date_ws_idx, "date_added"].notna()
    df.loc[date_ws_idx[mask_not_null], "date_added"] = " " + df.loc[date_ws_idx[mask_not_null], "date_added"].astype(str)

    case_idx = df.sample(n=25, random_state=11).index
    df.loc[case_idx, "type"] = df.loc[case_idx, "type"].str.lower()

    country_ws_idx = df.sample(n=35, random_state=12).index
    mask_c = df.loc[country_ws_idx, "country"].notna()
    df.loc[country_ws_idx[mask_c], "country"] = df.loc[country_ws_idx[mask_c], "country"].astype(str) + " "

    # 3. A few misplaced values (famous real-world quirk in Kaggle Netflix CSV: rating has duration)
    quirk_idx = df.sample(n=6, random_state=13).index
    for qi in quirk_idx:
        if pd.notna(df.loc[qi, "duration"]) and "min" in str(df.loc[qi, "duration"]):
            df.loc[qi, "rating"] = df.loc[qi, "duration"]
            df.loc[qi, "duration"] = np.nan

    # 4. Outlier release_year values to catch and fix during cleaning
    outlier_idx = df.sample(n=4, random_state=14).index
    df.loc[outlier_idx[:2], "release_year"] = 2035
    df.loc[outlier_idx[2:], "release_year"] = 1895

    # 5. Append duplicate rows
    dup_rows = df.sample(n=n_duplicates, random_state=15).copy()
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Shuffle slightly so duplicates aren't all at the bottom
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return df


def main() -> None:
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df = build_dataset(n_unique=3000, n_duplicates=50)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Generated raw dataset: {OUTPUT_PATH}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")
    print("Missing values per column:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string())


if __name__ == "__main__":
    main()
