"""Prediction Models & Content Clustering for Netflix Dataset.

Implemented cleanly in pure NumPy + Pandas so the pipeline executes reliably
with zero heavy binary dependencies across Python versions.

Tasks:
1. Regression — Predict `imdb_score`
   - Baseline Mean Predictor
   - Ridge Regression (L2-regularized closed-form linear model)
   - Gradient Boosted Decision Stumps (custom NumPy boosting ensemble)
2. Binary Classification — Predict "Hit" Title (`imdb_score >= 7.0`)
   - Logistic Regression (L2-regularized gradient descent)
   - Gaussian Naive Bayes
   - K-Nearest Neighbors (KNN, k=11)
3. Unsupervised Clustering — K-Means (k=5) title segmentation

Outputs:
- `models/model_results.json`
- `models/trained_weights.json` (used by the Streamlit & HTML live predictor!)
- `models/predictions_sample.csv`
- `docs/MODEL_CARD.md`
"""

from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd

SEED = 42
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "netflix_titles_cleaned.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_CARD_PATH = os.path.join(BASE_DIR, "docs", "MODEL_CARD.md")


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str], dict]:
    """Engineer standardized numeric + one-hot features for ML models."""
    work = df.copy()
    work["is_tv"] = (work["type"] == "TV Show").astype(float)
    work["movie_dur"] = np.where(work["type"] == "Movie", work["duration_num"], 0.0)
    work["tv_seasons"] = np.where(work["type"] == "TV Show", work["duration_num"], 0.0)
    work["log_votes"] = np.log1p(work["votes"].clip(lower=0))

    base_num_cols = [
        "is_tv", "release_year", "year_added", "movie_dur", "tv_seasons",
        "genre_count", "content_age", "log_votes", "popularity_score",
    ]

    top_genres = work["primary_genre"].value_counts().head(10).index.tolist()
    top_countries = work.loc[work["primary_country"] != "Unknown", "primary_country"].value_counts().head(8).index.tolist()
    top_ratings = ["TV-MA", "TV-14", "R", "PG-13", "TV-PG", "TV-Y7"]

    feat_parts = [work[base_num_cols].astype(float)]
    feature_names = list(base_num_cols)

    for g in top_genres:
        col_name = f"genre_{g}"
        feat_parts.append(pd.DataFrame({col_name: (work["primary_genre"] == g).astype(float)}))
        feature_names.append(col_name)

    for c in top_countries:
        col_name = f"country_{c}"
        feat_parts.append(pd.DataFrame({col_name: (work["primary_country"] == c).astype(float)}))
        feature_names.append(col_name)

    for r in top_ratings:
        col_name = f"rating_{r}"
        feat_parts.append(pd.DataFrame({col_name: (work["rating"] == r).astype(float)}))
        feature_names.append(col_name)

    X_df = pd.concat(feat_parts, axis=1)
    X = X_df.values.astype(float)

    meta = {
        "base_num_cols": base_num_cols,
        "top_genres": top_genres,
        "top_countries": top_countries,
        "top_ratings": top_ratings,
        "feature_names": feature_names,
    }
    return X, feature_names, meta


def train_test_split(X: np.ndarray, y_reg: np.ndarray, y_cls: np.ndarray, test_size: float = 0.2, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    split = int(len(X) * (1 - test_size))
    tr, te = idx[:split], idx[split:]
    return X[tr], X[te], y_reg[tr], y_reg[te], y_cls[tr], y_cls[te], tr, te


def standardize(X_train: np.ndarray, X_test: np.ndarray):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (X_train - mean) / std, (X_test - mean) / std, mean, std


# ─── Regression Models ───────────────────────────────────────────────────────
def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 12.0) -> tuple[np.ndarray, float]:
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    reg = np.eye(d + 1) * alpha
    reg[0, 0] = 0.0  # do not regularize intercept
    w = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
    return w[1:], float(w[0])


def predict_ridge(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return X @ w + b


def fit_gbdt_stumps(X: np.ndarray, y: np.ndarray, n_estimators: int = 85, lr: float = 0.14) -> tuple[float, list[dict]]:
    """Lightweight Gradient Boosted Decision Stumps in pure NumPy."""
    init_pred = float(np.mean(y))
    pred = np.full_like(y, init_pred, dtype=float)
    stumps: list[dict] = []
    n, d = X.shape

    for _ in range(n_estimators):
        resid = y - pred
        best_sse = float("inf")
        best_stump = None

        for j in range(d):
            col = X[:, j]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            thresholds = np.quantile(col, [0.15, 0.35, 0.5, 0.65, 0.85]) if len(uniq) > 6 else (uniq[:-1] + uniq[1:]) / 2.0
            for th in np.unique(thresholds):
                left_mask = col <= th
                right_mask = ~left_mask
                n_l = int(left_mask.sum())
                n_r = n - n_l
                if n_l < 15 or n_r < 15:
                    continue
                val_l = float(resid[left_mask].mean())
                val_r = float(resid[right_mask].mean())
                sse = float(np.sum((resid[left_mask] - val_l) ** 2) + np.sum((resid[right_mask] - val_r) ** 2))
                if sse < best_sse:
                    best_sse = sse
                    best_stump = {
                        "feature": int(j),
                        "threshold": float(th),
                        "left_val": val_l,
                        "right_val": val_r,
                        "gain": float(np.sum(resid ** 2) - sse),
                    }
        if best_stump is None:
            break
        col = X[:, best_stump["feature"]]
        step = np.where(col <= best_stump["threshold"], best_stump["left_val"], best_stump["right_val"])
        pred += lr * step
        best_stump["lr"] = lr
        stumps.append(best_stump)

    return init_pred, stumps


def predict_gbdt_stumps(X: np.ndarray, init_pred: float, stumps: list[dict]) -> np.ndarray:
    pred = np.full(X.shape[0], init_pred, dtype=float)
    for st in stumps:
        col = X[:, st["feature"]]
        pred += st["lr"] * np.where(col <= st["threshold"], st["left_val"], st["right_val"])
    return pred


def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}


# ─── Classification Models ───────────────────────────────────────────────────
def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def fit_logistic(X: np.ndarray, y: np.ndarray, lr: float = 0.25, epochs: int = 500, reg: float = 0.05) -> tuple[np.ndarray, float]:
    n, d = X.shape
    w = np.zeros(d, dtype=float)
    b = 0.0
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        diff = p - y
        grad_w = (X.T @ diff) / n + reg * w
        grad_b = float(np.mean(diff))
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def fit_gaussian_nb(X: np.ndarray, y: np.ndarray) -> dict:
    params = {}
    for cls in [0, 1]:
        Xc = X[y == cls]
        params[cls] = {
            "mean": Xc.mean(axis=0),
            "var": np.var(Xc, axis=0) + 1e-3,
            "prior": float(len(Xc) / len(X)),
        }
    return params


def predict_gaussian_nb(X: np.ndarray, params: dict) -> np.ndarray:
    log_probs = []
    for cls in [0, 1]:
        p = params[cls]
        lp = np.log(p["prior"] + 1e-12) - 0.5 * np.sum(
            np.log(2.0 * np.pi * p["var"]) + ((X - p["mean"]) ** 2) / p["var"], axis=1
        )
        log_probs.append(lp)
    return (log_probs[1] >= log_probs[0]).astype(int)


def predict_knn(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, k: int = 11) -> np.ndarray:
    preds = np.zeros(len(X_test), dtype=int)
    for i in range(len(X_test)):
        dists = np.sum((X_train - X_test[i]) ** 2, axis=1)
        nn_idx = np.argpartition(dists, k)[:k]
        preds[i] = 1 if y_train[nn_idx].mean() >= 0.5 else 0
    return preds


def cls_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


# ─── Clustering (K-Means) ────────────────────────────────────────────────────
def run_kmeans(df: pd.DataFrame, k: int = 5, seed: int = SEED) -> list[dict]:
    cols = ["imdb_score", "popularity_score", "release_year", "duration_num", "genre_count"]
    work = df.copy()
    work["log_votes"] = np.log1p(work["votes"].clip(lower=0))
    use_cols = cols + ["log_votes"]
    X = work[use_cols].values.astype(float)
    mean = X.mean(axis=0)
    std = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
    Xs = (X - mean) / std

    rng = np.random.default_rng(seed)
    centers = Xs[rng.choice(len(Xs), size=k, replace=False)]
    labels = np.zeros(len(Xs), dtype=int)
    for _ in range(40):
        dists = np.linalg.norm(Xs[:, None, :] - centers[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            if np.any(labels == c):
                centers[c] = Xs[labels == c].mean(axis=0)

    work["cluster"] = labels
    profiles = []
    # Assign human-readable labels based on cluster averages
    raw_profiles = []
    for c in range(k):
        sub = work[work["cluster"] == c]
        raw_profiles.append({
            "cluster_id": int(c),
            "count": int(len(sub)),
            "avg_imdb": round(float(sub["imdb_score"].mean()), 2),
            "avg_popularity": round(float(sub["popularity_score"].mean()), 1),
            "avg_release_year": int(round(sub["release_year"].mean())),
            "tv_share_pct": round(float((sub["type"] == "TV Show").mean() * 100), 1),
            "top_genre": str(sub["primary_genre"].mode().iloc[0]),
            "avg_votes": int(round(sub["votes"].mean())),
        })

    # Assign 5 distinct, interpretable segment names sorted by average IMDb score
    ordered = sorted(raw_profiles, key=lambda p: p["avg_imdb"], reverse=True)
    name_map: dict[int, str] = {}
    used_names: set[str] = set()
    for p in ordered:
        cid = p["cluster_id"]
        if p["avg_release_year"] < 2005 and "Classic & Legacy Catalog" not in used_names:
            label = "Classic & Legacy Catalog"
        elif p["avg_imdb"] >= 7.2 and "Critically Acclaimed Hits" not in used_names:
            label = "Critically Acclaimed Hits"
        elif p["tv_share_pct"] >= 50 and "Binge-Worthy TV Series" not in used_names:
            label = "Binge-Worthy TV Series"
        elif p["avg_imdb"] >= 6.4 and "Mainstream Crowd-Pleasers" not in used_names:
            label = "Mainstream Crowd-Pleasers"
        else:
            fallback_order = [
                "Niche & Casual Picks",
                "Mid-Tier Global Releases",
                "Emerging Catalog Titles",
            ]
            label = next((fb for fb in fallback_order if fb not in used_names), f"Segment {cid + 1}")
        name_map[cid] = label
        used_names.add(label)

    for p in raw_profiles:
        p["name"] = name_map[p["cluster_id"]]
        profiles.append(p)
    profiles.sort(key=lambda p: p["avg_imdb"], reverse=True)
    return profiles


def run_models(clean_path: str = CLEAN_PATH) -> dict:
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = pd.read_csv(clean_path)

    if "imdb_score" not in df.columns:
        raise ValueError("Dataset must contain `imdb_score` column to train prediction models.")

    X, feature_names, meta = build_feature_matrix(df)
    y_reg = df["imdb_score"].values.astype(float)
    y_cls = df["is_hit"].values.astype(int)

    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te, idx_tr, idx_te = train_test_split(X, y_reg, y_cls, test_size=0.2, seed=SEED)
    X_tr_s, X_te_s, mean, std = standardize(X_tr, X_te)

    # 1. Regression
    base_pred = np.full_like(yr_te, float(np.mean(yr_tr)))
    base_reg_m = reg_metrics(yr_te, base_pred)

    w_ridge, b_ridge = fit_ridge(X_tr_s, yr_tr, alpha=15.0)
    ridge_pred = np.clip(predict_ridge(X_te_s, w_ridge, b_ridge), 1.0, 10.0)
    ridge_m = reg_metrics(yr_te, ridge_pred)

    gbdt_init, gbdt_stumps = fit_gbdt_stumps(X_tr, yr_tr, n_estimators=85, lr=0.14)
    gbdt_pred = np.clip(predict_gbdt_stumps(X_te, gbdt_init, gbdt_stumps), 1.0, 10.0)
    gbdt_m = reg_metrics(yr_te, gbdt_pred)

    # Feature importance from Ridge absolute standardized weights
    feat_imp = sorted(
        [{"feature": f, "weight": round(float(w), 4), "abs_weight": round(float(abs(w)), 4)} for f, w in zip(feature_names, w_ridge)],
        key=lambda x: x["abs_weight"],
        reverse=True,
    )

    # 2. Classification (Hit >= 7.0)
    w_log, b_log = fit_logistic(X_tr_s, yc_tr.astype(float), lr=0.25, epochs=600, reg=0.04)
    log_probs = sigmoid(X_te_s @ w_log + b_log)
    log_pred = (log_probs >= 0.5).astype(int)
    log_m = cls_metrics(yc_te, log_pred)

    gnb_params = fit_gaussian_nb(X_tr_s, yc_tr)
    gnb_pred = predict_gaussian_nb(X_te_s, gnb_params)
    gnb_m = cls_metrics(yc_te, gnb_pred)

    knn_pred = predict_knn(X_tr_s, yc_tr, X_te_s, k=11)
    knn_m = cls_metrics(yc_te, knn_pred)

    # 3. Clustering
    clusters = run_kmeans(df, k=5, seed=SEED)

    # Save sample predictions CSV for inspection/charts
    sample_df = df.iloc[idx_te][["show_id", "title", "type", "primary_genre", "primary_country", "release_year", "rating", "duration", "votes", "popularity_score"]].copy()
    sample_df["actual_imdb"] = np.round(yr_te, 1)
    sample_df["pred_ridge"] = np.round(ridge_pred, 2)
    sample_df["pred_gbdt"] = np.round(gbdt_pred, 2)
    sample_df["actual_hit"] = yc_te
    sample_df["pred_hit_prob"] = np.round(log_probs, 3)
    sample_df["pred_hit_label"] = log_pred
    sample_df.to_csv(os.path.join(MODELS_DIR, "predictions_sample.csv"), index=False, encoding="utf-8")

    # Save trained weights for live dashboard predictor (Ridge + Logistic)
    weights_payload = {
        "meta": meta,
        "scaler_mean": [round(float(v), 6) for v in mean],
        "scaler_std": [round(float(v), 6) for v in std],
        "ridge_weights": [round(float(v), 6) for v in w_ridge],
        "ridge_intercept": round(float(b_ridge), 6),
        "logistic_weights": [round(float(v), 6) for v in w_log],
        "logistic_intercept": round(float(b_log), 6),
    }
    with open(os.path.join(MODELS_DIR, "trained_weights.json"), "w", encoding="utf-8") as f:
        json.dump(weights_payload, f, indent=2)

    results = {
        "train_size": int(len(X_tr)),
        "test_size": int(len(X_te)),
        "num_features": int(X.shape[1]),
        "target_hit_threshold": 7.0,
        "hit_class_balance_pct": round(float(y_cls.mean() * 100), 1),
        "regression": [
            {"model": "Baseline (Mean)", **base_reg_m},
            {"model": "Ridge Regression", **ridge_m},
            {"model": "Boosted Stumps (GBDT)", **gbdt_m},
        ],
        "classification": [
            {"model": "Logistic Regression", **log_m},
            {"model": "Gaussian Naive Bayes", **gnb_m},
            {"model": "K-Nearest Neighbors (k=11)", **knn_m},
        ],
        "top_features": feat_imp[:12],
        "clusters": clusters,
        "scatter_points": [
            {"actual": round(float(a), 2), "predicted": round(float(p), 2), "type": str(t)}
            for a, p, t in zip(yr_te[:300], ridge_pred[:300], df.iloc[idx_te[:300]]["type"].values)
        ],
    }

    with open(os.path.join(MODELS_DIR, "model_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    write_model_card(results)
    return results


def write_model_card(r: dict) -> None:
    os.makedirs(os.path.dirname(MODEL_CARD_PATH), exist_ok=True)
    best_reg = max(r["regression"], key=lambda x: x["r2"])
    best_cls = max(r["classification"], key=lambda x: x["f1"])
    log_cm = next(m["confusion_matrix"] for m in r["classification"] if m["model"] == "Logistic Regression")

    lines = [
        "# Prediction Model Card",
        "",
        "## Overview",
        f"- **Dataset Split:** 80% Train ({r['train_size']:,} titles) / 20% Test ({r['test_size']:,} titles), fixed seed `42`",
        f"- **Features Used:** {r['num_features']} standardized numeric + one-hot genre, country, and maturity-rating features",
        f"- **Hit Definition:** `imdb_score >= {r['target_hit_threshold']}` (positive class share: **{r['hit_class_balance_pct']}%**)",
        "- **Implementation:** Pure NumPy + Pandas (zero external ML binary dependencies)",
        "",
        "## 1. Regression Results (Predict `imdb_score`)",
        "| Model | RMSE | MAE | R² |",
        "|---|---:|---:|---:|",
    ]
    for m in r["regression"]:
        lines.append(f"| {m['model']} | {m['rmse']} | {m['mae']} | {m['r2']} |")

    lines += [
        "",
        f"**Best Regression Model:** **{best_reg['model']}** (R² = **{best_reg['r2']}**, RMSE = **{best_reg['rmse']}**)",
        "",
        "## 2. Classification Results (Predict Hit Title `>= 7.0`)",
        "| Model | Accuracy | Precision | Recall | F1-Score |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in r["classification"]:
        lines.append(f"| {m['model']} | {m['accuracy']} | {m['precision']} | {m['recall']} | {m['f1']} |")

    lines += [
        "",
        f"**Best Classification Model:** **{best_cls['model']}** (F1 = **{best_cls['f1']}**, Accuracy = **{best_cls['accuracy']}**)",
        "",
        "### Logistic Regression Confusion Matrix (Test Set)",
        "| | Predicted Non-Hit (0) | Predicted Hit (1) |",
        "|---|---:|---:|",
        f"| **Actual Non-Hit (0)** | {log_cm['tn']} (TN) | {log_cm['fp']} (FP) |",
        f"| **Actual Hit (1)** | {log_cm['fn']} (FN) | {log_cm['tp']} (TP) |",
        "",
        "## 3. Top Predictive Features (Ridge Standardized Weights)",
        "| Rank | Feature | Weight |",
        "|---:|---|---:|",
    ]
    for i, f in enumerate(r["top_features"][:10], 1):
        lines.append(f"| {i} | `{f['feature']}` | {f['weight']:+.4f} |")

    lines += [
        "",
        "## 4. K-Means Content Clusters (k = 5)",
        "| Cluster | Segment Name | Titles | Avg IMDb | Avg Popularity | TV Share | Top Genre |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for c in r["clusters"]:
        lines.append(
            f"| {c['cluster_id']} | {c['name']} | {c['count']:,} | {c['avg_imdb']} | {c['avg_popularity']} | {c['tv_share_pct']}% | {c['top_genre']} |"
        )

    lines += [
        "",
        "## 5. Limitations & Ethical Notes",
        "- The bundled dataset is synthetic and modeled after public Netflix catalog statistics; scores reflect injected patterns plus realistic noise.",
        "- Popularity and vote counts can reflect marketing spend and release recency rather than intrinsic quality.",
        "- When swapping in a real Kaggle CSV without `imdb_score`, use the EDA, cleaning, and visualization modules directly.",
        "",
    ]

    with open(MODEL_CARD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    r = run_models()
    print("=== PREDICTION MODELS SUMMARY ===")
    print(f"Train / Test split : {r['train_size']:,} / {r['test_size']:,} ({r['num_features']} features)")
    print("\nRegression (Predict IMDb Score):")
    for m in r["regression"]:
        print(f"  - {m['model']:25s} RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}  R2={m['r2']:.4f}")
    print("\nClassification (Predict Hit >= 7.0):")
    for m in r["classification"]:
        print(f"  - {m['model']:28s} Acc={m['accuracy']:.4f}  Prec={m['precision']:.4f}  Rec={m['recall']:.4f}  F1={m['f1']:.4f}")
    print("\nK-Means Clusters (k=5):")
    for c in r["clusters"]:
        print(f"  - Cluster {c['cluster_id']} ({c['name']}): {c['count']} titles, avg IMDb={c['avg_imdb']}")
    print(f"\nSaved artifacts to : {MODELS_DIR}")


if __name__ == "__main__":
    main()
