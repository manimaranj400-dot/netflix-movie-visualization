# Prediction Model Card

## Overview
- **Dataset Split:** 80% Train (2,400 titles) / 20% Test (600 titles), fixed seed `42`
- **Features Used:** 33 standardized numeric + one-hot genre, country, and maturity-rating features
- **Hit Definition:** `imdb_score >= 7.0` (positive class share: **31.8%**)
- **Implementation:** Pure NumPy + Pandas (zero external ML binary dependencies)

## 1. Regression Results (Predict `imdb_score`)
| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Baseline (Mean) | 0.677 | 0.5407 | -0.0045 |
| Ridge Regression | 0.5051 | 0.4036 | 0.4408 |
| Boosted Stumps (GBDT) | 0.52 | 0.4148 | 0.4075 |

**Best Regression Model:** **Ridge Regression** (R² = **0.4408**, RMSE = **0.5051**)

## 2. Classification Results (Predict Hit Title `>= 7.0`)
| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7883 | 0.6967 | 0.4857 | 0.5724 |
| Gaussian Naive Bayes | 0.7117 | 0.504 | 0.7143 | 0.591 |
| K-Nearest Neighbors (k=11) | 0.7617 | 0.6311 | 0.44 | 0.5185 |

**Best Classification Model:** **Gaussian Naive Bayes** (F1 = **0.591**, Accuracy = **0.7117**)

### Logistic Regression Confusion Matrix (Test Set)
| | Predicted Non-Hit (0) | Predicted Hit (1) |
|---|---:|---:|
| **Actual Non-Hit (0)** | 388 (TN) | 37 (FP) |
| **Actual Hit (1)** | 90 (FN) | 85 (TP) |

## 3. Top Predictive Features (Ridge Standardized Weights)
| Rank | Feature | Weight |
|---:|---|---:|
| 1 | `popularity_score` | +0.3297 |
| 2 | `is_tv` | +0.1822 |
| 3 | `tv_seasons` | +0.1332 |
| 4 | `movie_dur` | +0.1075 |
| 5 | `log_votes` | +0.0700 |
| 6 | `rating_TV-MA` | +0.0562 |
| 7 | `rating_TV-14` | +0.0475 |
| 8 | `rating_R` | +0.0406 |
| 9 | `genre_Documentaries` | +0.0369 |
| 10 | `year_added` | -0.0333 |

## 4. K-Means Content Clusters (k = 5)
| Cluster | Segment Name | Titles | Avg IMDb | Avg Popularity | TV Share | Top Genre |
|---:|---|---:|---:|---:|---:|---|
| 4 | Critically Acclaimed Hits | 427 | 7.49 | 83.9 | 90.6% | International TV Shows |
| 3 | Classic & Legacy Catalog | 261 | 6.78 | 70.8 | 26.4% | Sports Movies |
| 0 | Mainstream Crowd-Pleasers | 950 | 6.73 | 72.8 | 0.0% | International Movies |
| 1 | Binge-Worthy TV Series | 533 | 6.71 | 67.4 | 96.2% | TV Thrillers |
| 2 | Niche & Casual Picks | 829 | 5.99 | 58.0 | 2.9% | Children & Family Movies |

## 5. Limitations & Ethical Notes
- The bundled dataset is synthetic and modeled after public Netflix catalog statistics; scores reflect injected patterns plus realistic noise.
- Popularity and vote counts can reflect marketing spend and release recency rather than intrinsic quality.
- When swapping in a real Kaggle CSV without `imdb_score`, use the EDA, cleaning, and visualization modules directly.
