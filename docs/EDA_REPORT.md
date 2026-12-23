# Exploratory Data Analysis (EDA) Report

## 1. Executive Summary
- **Total Cleaned Titles:** 3,000
- **Movies vs. TV Shows:** 2,007 Movies (66.9%) vs. 993 TV Shows (33.1%)
- **Catalog Span:** Original releases from **1975** to **2025**, added to Netflix between **2012** and **2025**
- **Peak Addition Year:** **2019** (400 titles added)
- **Peak Release Month:** **Dec** (strong Q3/Q4 holiday seasonality)
- **Global Footprint:** **16** distinct primary countries
- **Average Release-to-Netflix Lag:** **5.0 years** (median **1.0 years**)

## 2. Content Format & Duration Insights
- **Movie Runtime:** Mean **95.3 min**, Median **95.0 min**, IQR **78.0–112.0 min** (range **42–178 min**)
- **TV Show Longevity:** Single-season series make up **50.5%** of all TV Shows.

## 3. Top 10 Genres
| Rank | Genre | Titles |
|---:|---|---:|
| 1 | Comedies | 315 |
| 2 | Crime Movies | 308 |
| 3 | Sports Movies | 306 |
| 4 | Music & Musicals | 305 |
| 5 | Stand-Up Comedy | 302 |
| 6 | International Movies | 292 |
| 7 | Dramas | 287 |
| 8 | Thrillers | 286 |
| 9 | Documentaries | 285 |
| 10 | Children & Family Movies | 281 |

## 4. Top 10 Content-Producing Countries
| Rank | Country | Titles |
|---:|---|---:|
| 1 | United States | 1,073 |
| 2 | India | 490 |
| 3 | United Kingdom | 279 |
| 4 | South Korea | 193 |
| 5 | Japan | 147 |
| 6 | France | 128 |
| 7 | Canada | 123 |
| 8 | Spain | 119 |
| 9 | Germany | 105 |
| 10 | Mexico | 104 |

## 5. Maturity Rating Breakdown
| Audience Tier | Titles | Share |
|---|---:|---:|
| Adults | 1,383 | 46.1% |
| Teens | 941 | 31.4% |
| Older Kids | 507 | 16.9% |
| Kids | 169 | 5.6% |

## 6. Ratings & Engagement Analysis
- **Overall Mean IMDb Score:** **6.63** (median **6.6**)
- **TV Shows vs. Movies Average:** TV Shows **7.0** vs. Movies **6.45**
- **Hit Title Rate (`imdb_score >= 7.0`):** **31.8%** overall (TV: **53.9%**, Movies: **20.9%**)
- **Average Popularity Index:** **69.2 / 100**
- **Median Vote Count:** **3,274**

### Highest-Rated Primary Genres (n >= 40)
| Genre | Mean Score | Median | Titles |
|---|---:|---:|---:|
| International TV Shows | 7.2 | 7.2 | 93 |
| Science & Nature TV | 7.15 | 7.1 | 97 |
| Docuseries | 7.1 | 7.1 | 68 |
| Anime Series | 7.1 | 7.0 | 85 |
| TV Comedies | 7.03 | 7.1 | 88 |
| TV Dramas | 7.02 | 7.0 | 85 |
| Crime TV Shows | 7.01 | 7.1 | 74 |
| TV Thrillers | 6.98 | 7.0 | 87 |

### Highest-Rated Countries (n >= 35)
| Country | Mean Score | Titles |
|---|---:|---:|
| South Korea | 6.93 | 158 |
| Italy | 6.85 | 62 |
| United Kingdom | 6.75 | 235 |
| India | 6.71 | 415 |
| Japan | 6.66 | 123 |
| Spain | 6.65 | 96 |
| Thailand | 6.64 | 52 |
| Germany | 6.63 | 81 |

## 7. Key Takeaways
1. Movies dominate the catalog volume (~69%), while TV Shows achieve noticeably higher average scores.
2. Content additions surged through 2019–2021 before stabilizing at a steady annual cadence.
3. The United States and India account for the largest production shares, followed by the UK, Japan, and South Korea.
4. Mature audiences (`TV-MA`, `TV-14`, `R`) represent the majority of Netflix's catalog.
5. Documentaries, Docuseries, Anime Series, and Crime TV Shows lead in average audience rating.
