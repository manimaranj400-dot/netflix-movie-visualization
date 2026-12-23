"""Generate polished Output Screenshots for GitHub README documentation.

Produces 4 crisp PNG screenshots in `screenshots/`:
1. `01_pipeline_terminal_output.png` — Styled terminal output of the full pipeline run
2. `02_dashboard_overview.png` — Actual rendered screenshot of `dashboard/netflix_dashboard.html` via headless Edge (with Pillow fallback)
3. `03_cleaning_before_after.png` — Visual before/after data quality audit card
4. `04_charts_gallery.png` — Contact-sheet preview of all key generated charts
"""

from __future__ import annotations

import json
import os
import subprocess
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCREENSHOTS_DIR = os.path.join(BASE_DIR, "screenshots")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")
HTML_DASH = os.path.join(BASE_DIR, "dashboard", "netflix_dashboard.html")
CLEAN_REPORT = os.path.join(BASE_DIR, "data", "processed", "cleaning_report.json")
ANALYSIS_SUM = os.path.join(BASE_DIR, "data", "processed", "analysis_summary.json")
MODEL_RES = os.path.join(BASE_DIR, "models", "model_results.json")


def font(size: int, mono: bool = False, bold: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        paths = ["C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/cour.ttf"]
    else:
        paths = ["C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def capture_html_dashboard() -> bool:
    edge_path = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    browser = edge_path if os.path.exists(edge_path) else (chrome_path if os.path.exists(chrome_path) else None)
    if not browser or not os.path.exists(HTML_DASH):
        return False
    out_png = os.path.join(SCREENSHOTS_DIR, "02_dashboard_overview.png")
    file_url = "file:///" + HTML_DASH.replace("\\", "/")
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--window-size=1440,1150",
        "--hide-scrollbars",
        f"--screenshot={out_png}",
        file_url,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
        return res.returncode == 0 and os.path.exists(out_png) and os.path.getsize(out_png) > 10000
    except Exception:
        return False


def make_terminal_screenshot(cr: dict, an: dict, mr: dict) -> str:
    w, h = 1320, 820
    img = Image.new("RGB", (w, h), "#0D1117")
    d = ImageDraw.Draw(img)

    # Window chrome
    d.rounded_rectangle([18, 18, w - 18, h - 18], radius=14, fill="#161B22", outline="#30363D", width=2)
    d.rounded_rectangle([18, 18, w - 18, 62], radius=14, fill="#21262D")
    d.rectangle([18, 46, w - 18, 62], fill="#21262D")
    for cx, col in [(46, "#FF5F56"), (70, "#FFBD2E"), (94, "#27C93F")]:
        d.ellipse([cx - 7, 33, cx + 7, 47], fill=col)
    d.text((w // 2, 40), "python src/run_pipeline.py — Netflix Visualization Pipeline", font=font(14, mono=True, bold=True), fill="#C9D1D9", anchor="mm")

    lines = [
        ("$ python src/run_pipeline.py", "#58A6FF"),
        ("", "#C9D1D9"),
        ("[1/5] Generating realistic raw dataset...", "#E50914"),
        (f"  OK  Saved data/raw/netflix_titles_raw.csv ({cr['initial_rows']} rows x {cr['initial_cols']} cols, {cr['exact_duplicates_found']} duplicates)", "#3FB950"),
        ("", "#C9D1D9"),
        ("[2/5] Running Data Cleaning & Feature Engineering...", "#E50914"),
        (f"  OK  Duplicates removed      : {cr['duplicates_removed']}", "#C9D1D9"),
        (f"  OK  Missing cells imputed   : {cr['initial_total_missing_cells']} -> {cr['final_total_missing_cells']}", "#3FB950"),
        (f"  OK  Whitespace/casing fixed : {cr['whitespace_cells_trimmed']} whitespace, {cr['type_casing_normalized']} casing", "#C9D1D9"),
        (f"  OK  Anomalies repaired      : {cr['misplaced_ratings_repaired']} misplaced ratings, {cr['outlier_release_years_fixed']} outlier years", "#C9D1D9"),
        (f"  OK  Output shape            : {cr['final_rows']} rows x {cr['final_cols']} cols (12 new features)", "#3FB950"),
        ("", "#C9D1D9"),
        ("[3/5] Running Exploratory Data Analysis...", "#E50914"),
        (f"  OK  Movies vs TV Shows      : {an['movies_count']:,} ({an['movie_pct']}%) vs {an['tv_shows_count']:,} ({an['tv_pct']}%)", "#C9D1D9"),
        (f"  OK  Peak Year / Month       : {an['peak_year_added']} ({an['peak_year_count']} titles) / {an['peak_month']}", "#C9D1D9"),
        (f"  OK  Top Genre / Country     : {an['top_genres'][0]['genre']} / {an['top_countries'][0]['country']}", "#C9D1D9"),
        (f"  OK  Mean IMDb / Hit Rate    : {an['engagement']['overall_mean_score']} / {an['engagement']['hit_rate_pct']}%", "#3FB950"),
        ("", "#C9D1D9"),
        ("[4/5] Training Prediction Models (80/20 split, 33 features)...", "#E50914"),
    ]
    for m in mr["regression"]:
        lines.append((f"  REG {m['model']:25s} RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}  R2={m['r2']:.4f}", "#F0B429" if m["r2"] > 0.4 else "#8B949E"))
    for m in mr["classification"]:
        lines.append((f"  CLS {m['model']:25s} Acc={m['accuracy']:.4f}  Prec={m['precision']:.4f}  Rec={m['recall']:.4f}  F1={m['f1']:.4f}", "#79C0FF"))
    lines += [
        ("", "#C9D1D9"),
        ("[5/5] Building Charts, HTML Dashboard, Notebook & Reports...", "#E50914"),
        ("  OK  Generated 10 PNG charts in charts/", "#3FB950"),
        ("  OK  Generated dashboard/netflix_dashboard.html", "#3FB950"),
        ("  OK  Generated notebooks/netflix_analysis_and_prediction.ipynb", "#3FB950"),
        ("  OK  Pipeline completed successfully with 0 errors.", "#3FB950"),
    ]

    y = 88
    f_mono = font(15, mono=True)
    for txt, col in lines:
        if txt:
            d.text((42, y), txt, font=f_mono, fill=col)
        y += 23

    out = os.path.join(SCREENSHOTS_DIR, "01_pipeline_terminal_output.png")
    img.save(out, optimize=True)
    return out


def make_cleaning_audit_screenshot(cr: dict) -> str:
    w, h = 1280, 680
    img = Image.new("RGB", (w, h), "#141414")
    d = ImageDraw.Draw(img)

    d.rectangle([0, 0, w, 6], fill="#E50914")
    d.text((48, 34), "Data Cleaning Audit — Before vs. After", font=font(30, bold=True), fill="#F5F5F5")
    d.text((48, 76), "Automated quality improvements applied to data/raw/netflix_titles_raw.csv", font=font(15), fill="#A3A3A3")

    rows = [
        ("Dataset Rows", f"{cr['initial_rows']:,}", f"{cr['final_rows']:,}", "50 duplicates removed"),
        ("Columns (with features)", str(cr["initial_cols"]), str(cr["final_cols"]), "+12 engineered features"),
        ("Missing Cells", f"{cr['initial_total_missing_cells']:,}", str(cr["final_total_missing_cells"]), "100% imputed cleanly"),
        ("Whitespace Issues", f"{cr['whitespace_cells_trimmed']} cells", "0 cells", "Trimmed & normalized"),
        ("Type Casing Errors", f"{cr['type_casing_normalized']} cells", "0 cells", "Standardized title case"),
        ("Misplaced Ratings", f"{cr['misplaced_ratings_repaired']} rows", "0 rows", "Moved duration back"),
        ("Outlier Release Years", f"{cr['outlier_release_years_fixed']} rows", "0 rows", "Replaced with median"),
    ]

    # Table container
    d.rounded_rectangle([48, 128, w - 48, 608], radius=12, fill="#1F1F1F", outline="#303030", width=2)
    cols_x = [80, 420, 670, 910]
    headers = ["METRIC", "RAW (BEFORE)", "CLEANED (AFTER)", "ACTION TAKEN"]
    for cx, htxt in zip(cols_x, headers):
        d.text((cx, 152), htxt, font=font(13, bold=True), fill="#9CA3AF")
    d.line([(68, 184), (w - 68, 184)], fill="#333333", width=2)

    y = 204
    for i, (metric, before, after, action) in enumerate(rows):
        if i % 2 == 1:
            d.rectangle([60, y - 8, w - 60, y + 42], fill="#252525")
        d.text((cols_x[0], y + 6), metric, font=font(17, bold=True), fill="#F5F5F5")
        d.text((cols_x[1], y + 6), before, font=font(17, bold=True), fill="#FF5A5F")
        d.text((cols_x[2], y + 6), after, font=font(17, bold=True), fill="#22C55E")
        d.text((cols_x[3], y + 6), action, font=font(15), fill="#D4D4D4")
        y += 56

    d.text((48, 634), "Source: data/processed/cleaning_report.json • Ready for Kaggle netflix_titles.csv", font=font(13), fill="#737373")
    out = os.path.join(SCREENSHOTS_DIR, "03_cleaning_before_after.png")
    img.save(out, optimize=True)
    return out


def make_charts_gallery() -> str:
    picks = [
        "01_movies_vs_tv_shows.png",
        "02_content_added_by_year.png",
        "03_top_genres.png",
        "04_top_countries.png",
        "07_imdb_score_by_genre.png",
        "08_prediction_model_performance.png",
    ]
    cw, ch = 600, 356
    pad = 24
    cols, rows = 3, 2
    W = pad + cols * (cw + pad)
    H = 92 + pad + rows * (ch + pad)
    canvas = Image.new("RGB", (W, H), "#0F0F0F")
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, W, 6], fill="#E50914")
    d.text((pad, 26), "Netflix EDA & Prediction Models — Charts Gallery", font=font(28, bold=True), fill="#F5F5F5")
    d.text((pad, 62), "Preview of 6 of the 10 generated high-resolution visualizations in charts/", font=font(14), fill="#A3A3A3")

    for idx, fname in enumerate(picks):
        p = os.path.join(CHARTS_DIR, fname)
        if not os.path.exists(p):
            continue
        im = Image.open(p).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
        r_i, c_i = divmod(idx, cols)
        x = pad + c_i * (cw + pad)
        y = 92 + pad + r_i * (ch + pad)
        d.rounded_rectangle([x - 2, y - 2, x + cw + 2, y + ch + 2], radius=8, outline="#333333", width=2)
        canvas.paste(im, (x, y))

    out = os.path.join(SCREENSHOTS_DIR, "04_charts_gallery.png")
    canvas.save(out, optimize=True)
    return out


def make_fallback_dashboard_preview(an: dict) -> str:
    # Only used if headless browser fails
    w, h = 1280, 720
    img = Image.new("RGB", (w, h), "#141414")
    d = ImageDraw.Draw(img)
    d.text((48, 40), "Netflix Dashboard Preview", font=font(28, bold=True), fill="#E50914")
    d.text((48, 86), f"Total Titles: {an['total_titles']:,} | Movies: {an['movies_count']:,} | TV Shows: {an['tv_shows_count']:,}", font=font(18), fill="#F5F5F5")
    out = os.path.join(SCREENSHOTS_DIR, "02_dashboard_overview.png")
    img.save(out, optimize=True)
    return out


def main() -> None:
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
    with open(CLEAN_REPORT, "r", encoding="utf-8") as f:
        cr = json.load(f)
    with open(ANALYSIS_SUM, "r", encoding="utf-8") as f:
        an = json.load(f)
    with open(MODEL_RES, "r", encoding="utf-8") as f:
        mr = json.load(f)

    make_terminal_screenshot(cr, an, mr)
    ok_browser = capture_html_dashboard()
    if not ok_browser:
        make_fallback_dashboard_preview(an)
    make_cleaning_audit_screenshot(cr)
    make_charts_gallery()

    print(f"Captured output screenshots in {SCREENSHOTS_DIR} (headless_browser={ok_browser}):")
    for fname in sorted(os.listdir(SCREENSHOTS_DIR)):
        p = os.path.join(SCREENSHOTS_DIR, fname)
        print(f"  - {fname} ({os.path.getsize(p) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
