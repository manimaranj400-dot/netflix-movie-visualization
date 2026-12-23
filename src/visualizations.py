"""Generate 10 Publication-Quality Netflix-Themed Charts (PNG).

Uses Pillow (PIL) with 2x supersampled anti-aliasing and crisp Windows/fallback
typography so charts render reliably without needing Matplotlib binaries.
All charts are saved to `charts/` at 1600x960 (or tailored aspect ratios).
"""

from __future__ import annotations

import json
import math
import os
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "netflix_titles_cleaned.csv")
SUMMARY_PATH = os.path.join(BASE_DIR, "data", "processed", "analysis_summary.json")
MODEL_RESULTS_PATH = os.path.join(BASE_DIR, "models", "model_results.json")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")

# Netflix Dark Palette
BG = "#141414"
CARD = "#1F1F1F"
GRID = "#2E2E2E"
TEXT = "#F5F5F5"
MUTED = "#B3B3B3"
RED = "#E50914"
RED_DARK = "#B20710"
CORAL = "#FF5A5F"
BLUE = "#3B82F6"
TEAL = "#14B8A6"
AMBER = "#F59E0B"
PURPLE = "#A855F7"
GREEN = "#22C55E"
PALETTE = [RED, "#FF4D4D", "#F97316", AMBER, TEAL, BLUE, PURPLE, "#EC4899", GREEN, "#64748B", "#8B5CF6", "#06B6D4"]

SCALE = 2  # 2x supersampling for crisp anti-aliased lines, curves & text


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size * SCALE)
    return ImageFont.load_default()


def new_canvas(w: int = 1280, h: int = 760) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (w * SCALE, h * SCALE), BG)
    draw = ImageDraw.Draw(img)
    return img, draw


def save_canvas(img: Image.Image, filename: str, w: int = 1280, h: int = 760) -> str:
    os.makedirs(CHARTS_DIR, exist_ok=True)
    out = img.resize((w, h), resample=Image.Resampling.LANCZOS)
    path = os.path.join(CHARTS_DIR, filename)
    out.save(path, format="PNG", optimize=True)
    return path


def draw_header(draw: ImageDraw.ImageDraw, title: str, subtitle: str, w: int = 1280) -> None:
    s = SCALE
    # Top Netflix red accent bar
    draw.rectangle([0, 0, w * s, 6 * s], fill=RED)
    # Brand pill
    draw.rounded_rectangle([48 * s, 28 * s, 148 * s, 54 * s], radius=4 * s, fill=RED)
    draw.text((98 * s, 41 * s), "NETFLIX EDA", font=load_font(12, bold=True), fill="#FFFFFF", anchor="mm")
    draw.text((48 * s, 72 * s), title, font=load_font(28, bold=True), fill=TEXT)
    draw.text((48 * s, 110 * s), subtitle, font=load_font(14, bold=False), fill=MUTED)
    draw.line([(48 * s, 138 * s), ((w - 48) * s, 138 * s)], fill=GRID, width=1 * s)


def draw_footer(draw: ImageDraw.ImageDraw, note: str, w: int = 1280, h: int = 760) -> None:
    s = SCALE
    draw.text((48 * s, (h - 26) * s), note, font=load_font(11), fill="#7A7A7A", anchor="lm")
    draw.text(((w - 48) * s, (h - 26) * s), "Source: Netflix Titles Sample Dataset (n=3,000)", font=load_font(11), fill="#7A7A7A", anchor="rm")


def chart_01_movies_vs_tv(summary: dict) -> str:
    w, h = 1280, 720
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Movies vs. TV Shows Distribution", "Share and total count of titles across the cleaned Netflix catalog", w)

    movies = summary["movies_count"]
    tv = summary["tv_shows_count"]
    total = summary["total_titles"]
    m_pct = summary["movie_pct"]
    t_pct = summary["tv_pct"]

    # Donut chart on left
    cx, cy, r_out, r_in = 370 * s, 415 * s, 185 * s, 112 * s
    bbox = [cx - r_out, cy - r_out, cx + r_out, cy + r_out]
    m_angle = 360 * (movies / total)
    draw.pieslice(bbox, start=-90, end=-90 + m_angle, fill=RED)
    draw.pieslice(bbox, start=-90 + m_angle, end=270, fill=BLUE)
    draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], fill=BG)
    draw.text((cx, cy - 14 * s), f"{total:,}", font=load_font(40, bold=True), fill=TEXT, anchor="mm")
    draw.text((cx, cy + 26 * s), "TOTAL TITLES", font=load_font(13, bold=True), fill=MUTED, anchor="mm")

    # Right summary cards + horizontal comparison bar
    cards = [
        ("MOVIES", f"{movies:,}", f"{m_pct}% of catalog", RED, 670, 230),
        ("TV SHOWS", f"{tv:,}", f"{t_pct}% of catalog", BLUE, 670, 390),
    ]
    for label, val, sub, color, x, y in cards:
        draw.rounded_rectangle([x * s, y * s, 1190 * s, (y + 125) * s], radius=12 * s, fill=CARD, outline="#333333", width=1 * s)
        draw.rounded_rectangle([x * s, y * s, (x + 10) * s, (y + 125) * s], radius=4 * s, fill=color)
        draw.text(((x + 34) * s, (y + 26) * s), label, font=load_font(14, bold=True), fill=color)
        draw.text(((x + 34) * s, (y + 52) * s), val, font=load_font(38, bold=True), fill=TEXT)
        draw.text(((x + 320) * s, (y + 68) * s), sub, font=load_font(18), fill=MUTED, anchor="lm")

    # Ratio bar
    bx0, by0, bx1, by1 = 670 * s, 565 * s, 1190 * s, 600 * s
    split_x = bx0 + int((bx1 - bx0) * (movies / total))
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=8 * s, fill=BLUE)
    draw.rounded_rectangle([bx0, by0, split_x, by1], radius=8 * s, fill=RED)
    draw.text((bx0, by0 - 20 * s), f"Ratio: {movies / max(tv, 1):.2f} Movies per 1 TV Show", font=load_font(13, bold=True), fill=MUTED)

    draw_footer(draw, "01 • Content Format Breakdown", w, h)
    return save_canvas(img, "01_movies_vs_tv_shows.png", w, h)


def chart_02_content_by_year(summary: dict) -> str:
    w, h = 1280, 760
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Content Added to Netflix by Year", "Annual additions of Movies, TV Shows, and Total Catalog Growth (2012–2025)", w)

    data = summary["yearly_additions"]
    years = [d["year"] for d in data]
    movies = [d["movies"] for d in data]
    tvs = [d["tv_shows"] for d in data]
    totals = [d["total"] for d in data]

    left, top, right, bottom = 100 * s, 210 * s, 1210 * s, 645 * s
    pw, ph = right - left, bottom - top
    y_max = int(math.ceil(max(totals) / 50.0) * 50)

    # Grid lines
    for i in range(6):
        val = int(y_max * i / 5)
        yy = bottom - int(ph * (val / y_max))
        draw.line([(left, yy), (right, yy)], fill=GRID, width=1 * s)
        draw.text((left - 16 * s, yy), str(val), font=load_font(12), fill=MUTED, anchor="rm")

    def x_pos(idx: int) -> int:
        return left + int(pw * idx / max(len(years) - 1, 1))

    def y_pos(val: float) -> int:
        return bottom - int(ph * (val / y_max))

    # Subtle shaded area under Total
    total_pts = [(x_pos(i), y_pos(v)) for i, v in enumerate(totals)]
    area_pts = [(left, bottom)] + total_pts + [(right, bottom)]
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.polygon(area_pts, fill=(229, 9, 20, 35))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Draw lines
    for vals, color, lw in [(totals, TEXT, 3), (movies, RED, 3), (tvs, BLUE, 3)]:
        pts = [(x_pos(i), y_pos(v)) for i, v in enumerate(vals)]
        draw.line(pts, fill=color, width=lw * s, joint="curve")
        for px, py in pts:
            r = 4 * s
            draw.ellipse([px - r, py - r, px + r, py + r], fill=color, outline=BG, width=2 * s)

    # Peak annotation
    peak_i = int(np.argmax(totals))
    ppx, ppy = x_pos(peak_i), y_pos(totals[peak_i])
    draw.text((ppx, ppy - 22 * s), f"Peak: {totals[peak_i]} ({years[peak_i]})", font=load_font(12, bold=True), fill=AMBER, anchor="mb")

    # X axis labels
    for i, yr in enumerate(years):
        draw.text((x_pos(i), bottom + 22 * s), str(yr), font=load_font(12), fill=MUTED, anchor="mt")

    # Legend
    leg_x = 100 * s
    for label, color in [("Total Added", TEXT), ("Movies", RED), ("TV Shows", BLUE)]:
        draw.line([(leg_x, 176 * s), (leg_x + 28 * s, 176 * s)], fill=color, width=4 * s)
        draw.text((leg_x + 36 * s, 176 * s), label, font=load_font(13, bold=True), fill=TEXT, anchor="lm")
        leg_x += 165 * s

    draw_footer(draw, "02 • Temporal Growth Trend", w, h)
    return save_canvas(img, "02_content_added_by_year.png", w, h)


def draw_horizontal_bar_chart(
    filename: str,
    title: str,
    subtitle: str,
    items: list[tuple[str, float]],
    bar_color: str = RED,
    value_fmt: str = "{:.0f}",
    footer: str = "",
    highlight_top: int = 3,
    alt_color: str = "#52525B",
    x_label: str = "Number of Titles",
) -> str:
    w, h = 1280, 760
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, title, subtitle, w)

    left, top, right, bottom = 290 * s, 185 * s, 1175 * s, 665 * s
    pw, ph = right - left, bottom - top
    n = len(items)
    max_val = max(v for _, v in items) * 1.12
    row_h = ph / n
    bar_h = row_h * 0.62

    # Grid lines
    for i in range(6):
        val = max_val * i / 5
        xx = left + int(pw * (val / max_val))
        draw.line([(xx, top), (xx, bottom)], fill=GRID, width=1 * s)
        draw.text((xx, bottom + 14 * s), value_fmt.format(val), font=load_font(11), fill=MUTED, anchor="mt")

    draw.text(((left + right) // 2, bottom + 40 * s), x_label, font=load_font(12, bold=True), fill=MUTED, anchor="mt")

    for i, (label, val) in enumerate(items):
        cy = top + row_h * (i + 0.5)
        y0, y1 = int(cy - bar_h / 2), int(cy + bar_h / 2)
        bw = int(pw * (val / max_val))
        col = bar_color if i < highlight_top else alt_color
        draw.rounded_rectangle([left, y0, left + bw, y1], radius=5 * s, fill=col)
        # Subtle label truncation
        lbl = label if len(label) <= 28 else label[:26] + "…"
        draw.text((left - 14 * s, cy), lbl, font=load_font(13, bold=(i < highlight_top)), fill=TEXT if i < highlight_top else MUTED, anchor="rm")
        draw.text((left + bw + 10 * s, cy), value_fmt.format(val), font=load_font(12, bold=True), fill=TEXT, anchor="lm")

    draw_footer(draw, footer, w, h)
    return save_canvas(img, filename, w, h)


def chart_03_top_genres(summary: dict) -> str:
    items = [(d["genre"], float(d["count"])) for d in summary["top_genres"][:12]]
    return draw_horizontal_bar_chart(
        "03_top_genres.png",
        "Top 12 Genres on Netflix",
        "Multi-label genre tag counts across Movies & TV Shows",
        items,
        bar_color=RED,
        alt_color="#7F1D1D",
        highlight_top=3,
        footer="03 • Genre Popularity",
        x_label="Title Mentions",
    )


def chart_04_top_countries(summary: dict) -> str:
    items = [(d["country"], float(d["count"])) for d in summary["top_countries"][:12]]
    return draw_horizontal_bar_chart(
        "04_top_countries.png",
        "Top 12 Content-Producing Countries",
        "Production volume including international co-productions (excluding Unknown)",
        items,
        bar_color=BLUE,
        alt_color="#1E3A5F",
        highlight_top=3,
        footer="04 • Global Production Footprint",
        x_label="Titles Produced",
    )


def chart_05_rating_distribution(summary: dict) -> str:
    w, h = 1280, 760
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Content Maturity Rating Distribution", "Individual rating codes and simplified audience tiers", w)

    ratings = list(summary["rating_counts"].items())
    left, top, right, bottom = 95 * s, 200 * s, 830 * s, 635 * s
    pw, ph = right - left, bottom - top
    max_val = max(v for _, v in ratings) * 1.15
    n = len(ratings)
    slot_w = pw / n
    bar_w = slot_w * 0.64

    for i in range(6):
        val = int(max_val * i / 5)
        yy = bottom - int(ph * (val / max_val))
        draw.line([(left, yy), (right, yy)], fill=GRID, width=1 * s)
        draw.text((left - 12 * s, yy), str(val), font=load_font(11), fill=MUTED, anchor="rm")

    for i, (code, cnt) in enumerate(ratings):
        cx = left + slot_w * (i + 0.5)
        x0, x1 = int(cx - bar_w / 2), int(cx + bar_w / 2)
        bh = int(ph * (cnt / max_val))
        color = RED if code in {"TV-MA", "R"} else (AMBER if code in {"TV-14", "PG-13"} else TEAL)
        draw.rounded_rectangle([x0, bottom - bh, x1, bottom], radius=5 * s, fill=color)
        draw.text((cx, bottom - bh - 10 * s), str(cnt), font=load_font(11, bold=True), fill=TEXT, anchor="mb")
        draw.text((cx, bottom + 18 * s), code, font=load_font(12, bold=True), fill=TEXT, anchor="mt")

    # Right panel: Audience Tier Summary
    draw.rounded_rectangle([875 * s, 200 * s, 1225 * s, 635 * s], radius=12 * s, fill=CARD, outline="#333333", width=1 * s)
    draw.text((905 * s, 228 * s), "Audience Tiers", font=load_font(18, bold=True), fill=TEXT)
    tier_colors = {"Adults": RED, "Teens": AMBER, "Older Kids": BLUE, "Kids": TEAL}
    y_cur = 285
    total = summary["total_titles"]
    for tier, cnt in summary["rating_group_counts"].items():
        pct = cnt / total * 100
        col = tier_colors.get(tier, MUTED)
        draw.text((905 * s, y_cur * s), tier, font=load_font(14, bold=True), fill=TEXT)
        draw.text((1195 * s, y_cur * s), f"{cnt:,} ({pct:.1f}%)", font=load_font(13), fill=MUTED, anchor="ra")
        bar_x0, bar_x1 = 905 * s, 1195 * s
        draw.rounded_rectangle([bar_x0, (y_cur + 28) * s, bar_x1, (y_cur + 46) * s], radius=6 * s, fill="#2E2E2E")
        fill_x = bar_x0 + int((bar_x1 - bar_x0) * (cnt / total))
        draw.rounded_rectangle([bar_x0, (y_cur + 28) * s, fill_x, (y_cur + 46) * s], radius=6 * s, fill=col)
        y_cur += 82

    draw_footer(draw, "05 • Audience & Maturity Ratings", w, h)
    return save_canvas(img, "05_rating_distribution.png", w, h)


def chart_06_movie_duration(df: pd.DataFrame, summary: dict) -> str:
    w, h = 1280, 760
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Movie Duration Distribution", "Runtime histogram (minutes) with mean, median, and interquartile range", w)

    durations = df.loc[df["type"] == "Movie", "duration_num"].values
    mds = summary["movie_duration_stats"]
    bins = np.arange(40, 205, 10)
    counts, edges = np.histogram(durations, bins=bins)

    left, top, right, bottom = 95 * s, 210 * s, 1210 * s, 645 * s
    pw, ph = right - left, bottom - top
    max_c = int(max(counts) * 1.15)

    for i in range(6):
        val = int(max_c * i / 5)
        yy = bottom - int(ph * (val / max_c))
        draw.line([(left, yy), (right, yy)], fill=GRID, width=1 * s)
        draw.text((left - 12 * s, yy), str(val), font=load_font(11), fill=MUTED, anchor="rm")

    slot_w = pw / len(counts)
    for i, c in enumerate(counts):
        x0 = int(left + i * slot_w + 3 * s)
        x1 = int(left + (i + 1) * slot_w - 3 * s)
        bh = int(ph * (c / max_c))
        col = RED if 80 <= edges[i] < 120 else "#6B1D20"
        draw.rounded_rectangle([x0, bottom - bh, x1, bottom], radius=4 * s, fill=col)

    # X ticks
    for e in range(40, 201, 20):
        xx = left + int(pw * (e - 40) / 160)
        draw.text((xx, bottom + 16 * s), f"{e}m", font=load_font(11), fill=MUTED, anchor="mt")

    # Mean & Median vertical lines
    for label, val, col, y_off in [
        (f"Median: {mds['median']} min", mds["median"], TEAL, 20),
        (f"Mean: {mds['mean']} min", mds["mean"], AMBER, 48),
    ]:
        xx = left + int(pw * (val - 40) / 160)
        for yy in range(top, bottom, 14 * s):
            draw.line([(xx, yy), (xx, min(yy + 8 * s, bottom))], fill=col, width=3 * s)
        draw.rounded_rectangle([xx + 8 * s, (top + y_off - 10) * s, xx + 175 * s, (top + y_off + 14) * s], radius=4 * s, fill=CARD, outline=col, width=1 * s)
        draw.text((xx + 16 * s, (top + y_off + 2) * s), label, font=load_font(12, bold=True), fill=col, anchor="lm")

    # Summary badge
    draw.rounded_rectangle([940 * s, 210 * s, 1210 * s, 325 * s], radius=10 * s, fill=CARD, outline="#333333", width=1 * s)
    draw.text((962 * s, 228 * s), "Runtime Stats", font=load_font(14, bold=True), fill=TEXT)
    draw.text((962 * s, 256 * s), f"IQR: {mds['q25']} – {mds['q75']} min", font=load_font(13), fill=MUTED)
    draw.text((962 * s, 280 * s), f"Range: {mds['min']} – {mds['max']} min", font=load_font(13), fill=MUTED)
    draw.text((962 * s, 304 * s), f"Std Dev: {mds['std']} min", font=load_font(13), fill=MUTED)

    draw_footer(draw, "06 • Movie Runtime Analysis", w, h)
    return save_canvas(img, "06_movie_duration_distribution.png", w, h)


def chart_07_score_by_genre(summary: dict) -> str:
    w, h = 1280, 760
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Average IMDb Score by Primary Genre", "Mean score with ±1 standard deviation band (genres with n >= 40)", w)

    rows = summary["score_by_genre"][:12]
    left, top, right, bottom = 290 * s, 185 * s, 1170 * s, 665 * s
    pw, ph = right - left, bottom - top
    x_min, x_max = 4.5, 8.2

    for tick in [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]:
        xx = left + int(pw * (tick - x_min) / (x_max - x_min))
        draw.line([(xx, top), (xx, bottom)], fill=GRID, width=1 * s)
        draw.text((xx, bottom + 14 * s), f"{tick:.1f}", font=load_font(11), fill=MUTED, anchor="mt")

    # Hit threshold line (7.0)
    hx = left + int(pw * (7.0 - x_min) / (x_max - x_min))
    for yy in range(top, bottom, 14 * s):
        draw.line([(hx, yy), (hx, min(yy + 8 * s, bottom))], fill=GREEN, width=2 * s)
    draw.text((hx, top - 16 * s), "Hit Threshold (7.0)", font=load_font(11, bold=True), fill=GREEN, anchor="mb")

    row_h = ph / len(rows)
    for i, r in enumerate(rows):
        cy = int(top + row_h * (i + 0.5))
        lo = max(x_min, r["mean"] - r["std"])
        hi = min(x_max, r["mean"] + r["std"])
        lx = left + int(pw * (lo - x_min) / (x_max - x_min))
        rx = left + int(pw * (hi - x_min) / (x_max - x_min))
        mx = left + int(pw * (r["mean"] - x_min) / (x_max - x_min))

        # Std whisker
        draw.line([(lx, cy), (rx, cy)], fill="#52525B", width=4 * s)
        draw.line([(lx, cy - 8 * s), (lx, cy + 8 * s)], fill="#71717A", width=2 * s)
        draw.line([(rx, cy - 8 * s), (rx, cy + 8 * s)], fill="#71717A", width=2 * s)
        # Mean dot
        dot_col = GREEN if r["mean"] >= 7.0 else (AMBER if r["mean"] >= 6.5 else CORAL)
        draw.ellipse([mx - 9 * s, cy - 9 * s, mx + 9 * s, cy + 9 * s], fill=dot_col, outline=BG, width=2 * s)

        lbl = r["genre"] if len(r["genre"]) <= 27 else r["genre"][:25] + "…"
        draw.text((left - 14 * s, cy), lbl, font=load_font(13, bold=(i < 3)), fill=TEXT, anchor="rm")
        draw.text((rx + 12 * s, cy), f"{r['mean']:.2f} (n={r['count']})", font=load_font(11, bold=True), fill=MUTED, anchor="lm")

    draw_footer(draw, "07 • Audience Score Comparison", w, h)
    return save_canvas(img, "07_imdb_score_by_genre.png", w, h)


def chart_08_prediction_models(results: dict) -> str:
    w, h = 1360, 780
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Prediction Model Performance Summary", "Regression (IMDb Score) • Classification (Hit >= 7.0) • Logistic Confusion Matrix", w)

    # Panel 1: Actual vs Predicted Scatter (Ridge)
    p1 = (85 * s, 210 * s, 500 * s, 610 * s)
    draw.rounded_rectangle([55 * s, 165 * s, 520 * s, 690 * s], radius=12 * s, fill=CARD, outline="#333333", width=1 * s)
    draw.text((78 * s, 182 * s), "Actual vs. Predicted IMDb (Ridge)", font=load_font(15, bold=True), fill=TEXT)

    min_v, max_v = 4.0, 9.2
    for t in [4.5, 5.5, 6.5, 7.5, 8.5]:
        xx = p1[0] + int((p1[2] - p1[0]) * (t - min_v) / (max_v - min_v))
        yy = p1[3] - int((p1[3] - p1[1]) * (t - min_v) / (max_v - min_v))
        draw.line([(xx, p1[1]), (xx, p1[3])], fill=GRID, width=1 * s)
        draw.line([(p1[0], yy), (p1[2], yy)], fill=GRID, width=1 * s)
        draw.text((xx, p1[3] + 10 * s), f"{t:.1f}", font=load_font(10), fill=MUTED, anchor="mt")
        draw.text((p1[0] - 8 * s, yy), f"{t:.1f}", font=load_font(10), fill=MUTED, anchor="rm")

    # Ideal y=x line
    draw.line([(p1[0], p1[3]), (p1[2], p1[1])], fill=GREEN, width=2 * s)
    for pt in results["scatter_points"]:
        ax = min(max(pt["actual"], min_v), max_v)
        px = min(max(pt["predicted"], min_v), max_v)
        xx = p1[0] + int((p1[2] - p1[0]) * (ax - min_v) / (max_v - min_v))
        yy = p1[3] - int((p1[3] - p1[1]) * (px - min_v) / (max_v - min_v))
        col = BLUE if pt["type"] == "TV Show" else RED
        draw.ellipse([xx - 4 * s, yy - 4 * s, xx + 4 * s, yy + 4 * s], fill=col)

    ridge_m = next(m for m in results["regression"] if "Ridge" in m["model"])
    draw.text((78 * s, 650 * s), f"RMSE: {ridge_m['rmse']}   MAE: {ridge_m['mae']}   R²: {ridge_m['r2']}", font=load_font(12, bold=True), fill=AMBER)

    # Panel 2: Classification Metrics Comparison
    draw.rounded_rectangle([545 * s, 165 * s, 965 * s, 690 * s], radius=12 * s, fill=CARD, outline="#333333", width=1 * s)
    draw.text((570 * s, 182 * s), "Hit Classifier Comparison (F1 & Acc)", font=load_font(15, bold=True), fill=TEXT)

    cls_list = results["classification"]
    y0 = 240
    for m in cls_list:
        draw.text((570 * s, y0 * s), m["model"], font=load_font(13, bold=True), fill=TEXT)
        for label, key, col, off in [("Accuracy", "accuracy", BLUE, 28), ("Precision", "precision", TEAL, 58), ("Recall", "recall", AMBER, 88), ("F1-Score", "f1", RED, 118)]:
            val = m[key]
            draw.text((570 * s, (y0 + off + 8) * s), label, font=load_font(11), fill=MUTED, anchor="lm")
            bx0, bx1 = 655 * s, 900 * s
            draw.rounded_rectangle([bx0, (y0 + off) * s, bx1, (y0 + off + 16) * s], radius=4 * s, fill="#2E2E2E")
            fw = bx0 + int((bx1 - bx0) * val)
            draw.rounded_rectangle([bx0, (y0 + off) * s, fw, (y0 + off + 16) * s], radius=4 * s, fill=col)
            draw.text((908 * s, (y0 + off + 8) * s), f"{val:.2f}", font=load_font(11, bold=True), fill=TEXT, anchor="lm")
        y0 += 148

    # Panel 3: Confusion Matrix + Top Features
    draw.rounded_rectangle([990 * s, 165 * s, 1310 * s, 435 * s], radius=12 * s, fill=CARD, outline="#333333", width=1 * s)
    draw.text((1015 * s, 182 * s), "Confusion Matrix (Logistic)", font=load_font(15, bold=True), fill=TEXT)
    cm = cls_list[0]["confusion_matrix"]
    cells = [
        (0, 0, "TN", cm["tn"], "#1E3A5F"),
        (1, 0, "FP", cm["fp"], "#5C1D24"),
        (0, 1, "FN", cm["fn"], "#5C1D24"),
        (1, 1, "TP", cm["tp"], "#14532D"),
    ]
    cw, ch = 112 * s, 82 * s
    ox, oy = 1068 * s, 240 * s
    draw.text((ox + cw // 2, oy - 16 * s), "Pred 0", font=load_font(11, bold=True), fill=MUTED, anchor="mb")
    draw.text((ox + cw + cw // 2 + 8 * s, oy - 16 * s), "Pred 1", font=load_font(11, bold=True), fill=MUTED, anchor="mb")
    draw.text((ox - 12 * s, oy + ch // 2), "Act 0", font=load_font(11, bold=True), fill=MUTED, anchor="rm")
    draw.text((ox - 12 * s, oy + ch + ch // 2 + 8 * s), "Act 1", font=load_font(11, bold=True), fill=MUTED, anchor="rm")
    for cx_i, cy_i, tag, val, bg in cells:
        x0 = ox + cx_i * (cw + 8 * s)
        y0_c = oy + cy_i * (ch + 8 * s)
        draw.rounded_rectangle([x0, y0_c, x0 + cw, y0_c + ch], radius=8 * s, fill=bg)
        draw.text((x0 + cw // 2, y0_c + 28 * s), str(val), font=load_font(22, bold=True), fill=TEXT, anchor="mm")
        draw.text((x0 + cw // 2, y0_c + 58 * s), tag, font=load_font(11, bold=True), fill=MUTED, anchor="mm")

    # Top regression models mini-table
    draw.rounded_rectangle([990 * s, 455 * s, 1310 * s, 690 * s], radius=12 * s, fill=CARD, outline="#333333", width=1 * s)
    draw.text((1015 * s, 475 * s), "Regression Leaderboard", font=load_font(15, bold=True), fill=TEXT)
    yy = 520
    for m in results["regression"]:
        short = m["model"].replace("Boosted Stumps (GBDT)", "Boosted Stumps")
        draw.text((1015 * s, yy * s), short, font=load_font(12, bold=True), fill=TEXT)
        draw.text((1015 * s, (yy + 20) * s), f"RMSE {m['rmse']:.3f} • MAE {m['mae']:.3f} • R² {m['r2']:.3f}", font=load_font(11), fill=AMBER if m["r2"] > 0.4 else MUTED)
        yy += 54

    draw_footer(draw, "08 • Machine Learning Evaluation (80/20 Split)", w, h)
    return save_canvas(img, "08_prediction_model_performance.png", w, h)


def interpolate_color(val: float, c_low: tuple[int, int, int], c_high: tuple[int, int, int]) -> str:
    val = max(0.0, min(1.0, val))
    r = int(c_low[0] + (c_high[0] - c_low[0]) * val)
    g = int(c_low[1] + (c_high[1] - c_low[1]) * val)
    b = int(c_low[2] + (c_high[2] - c_low[2]) * val)
    return f"#{r:02x}{g:02x}{b:02x}"


def chart_09_monthly_heatmap(summary: dict) -> str:
    w, h = 1280, 740
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Monthly Release Seasonality Heatmap", "Titles added by Year × Month (recent 8 years) highlighting Q3/Q4 spikes", w)

    hm = summary["heatmap_data"]
    years = hm["years"]
    months = hm["months"]
    mat = np.array(hm["matrix"], dtype=float)
    vmax = float(mat.max()) if mat.max() > 0 else 1.0

    left, top, right, bottom = 140 * s, 210 * s, 1185 * s, 635 * s
    cw = (right - left) / len(months)
    ch = (bottom - top) / len(years)

    for j, m_name in enumerate(months):
        draw.text((int(left + (j + 0.5) * cw), top - 16 * s), m_name, font=load_font(13, bold=True), fill=TEXT, anchor="mb")

    for i, yr in enumerate(years):
        draw.text((left - 18 * s, int(top + (i + 0.5) * ch)), str(yr), font=load_font(13, bold=True), fill=TEXT, anchor="rm")
        for j in range(len(months)):
            v = mat[i, j]
            col = interpolate_color(v / vmax, (34, 34, 38), (229, 9, 20))
            x0 = int(left + j * cw + 3 * s)
            y0 = int(top + i * ch + 3 * s)
            x1 = int(left + (j + 1) * cw - 3 * s)
            y1 = int(top + (i + 1) * ch - 3 * s)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=6 * s, fill=col)
            txt_col = "#FFFFFF" if (v / vmax) > 0.35 else MUTED
            draw.text(((x0 + x1) // 2, (y0 + y1) // 2), str(int(v)), font=load_font(12, bold=True), fill=txt_col, anchor="mm")

    draw_footer(draw, "09 • Seasonality Heatmap", w, h)
    return save_canvas(img, "09_monthly_release_heatmap.png", w, h)


def chart_10_correlation_heatmap(summary: dict) -> str:
    w, h = 1280, 780
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Feature Correlation Matrix", "Pearson correlations across numerical Netflix catalog & engagement features", w)

    cm = summary["corr_matrix"]
    cols = [c.replace("_", " ").title().replace("Imdb", "IMDb") for c in cm["columns"]]
    mat = np.array(cm["values"], dtype=float)
    n = len(cols)

    left, top, right, bottom = 225 * s, 210 * s, 1085 * s, 680 * s
    cw = (right - left) / n
    ch = (bottom - top) / n

    for i in range(n):
        draw.text((left - 14 * s, int(top + (i + 0.5) * ch)), cols[i], font=load_font(12, bold=True), fill=TEXT, anchor="rm")
        short_col = cols[i].replace(" Score", "").replace(" Count", "").replace(" Year", "\nYear")
        draw.text((int(left + (i + 0.5) * cw), top - 16 * s), short_col.replace("\n", " "), font=load_font(10, bold=True), fill=MUTED, anchor="mb")
        for j in range(n):
            v = mat[i, j]
            if v >= 0:
                col = interpolate_color(v, (38, 38, 42), (229, 9, 20))
            else:
                col = interpolate_color(-v, (38, 38, 42), (59, 130, 246))
            x0 = int(left + j * cw + 3 * s)
            y0 = int(top + i * ch + 3 * s)
            x1 = int(left + (j + 1) * cw - 3 * s)
            y1 = int(top + (i + 1) * ch - 3 * s)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=5 * s, fill=col)
            txt_col = "#FFFFFF" if abs(v) > 0.35 else TEXT
            draw.text(((x0 + x1) // 2, (y0 + y1) // 2), f"{v:+.2f}", font=load_font(12, bold=True), fill=txt_col, anchor="mm")

    # Color scale legend
    lx, ly0, ly1 = 1125 * s, 245 * s, 645 * s
    steps = 60
    for k in range(steps):
        frac = 1.0 - (k / (steps - 1)) * 2.0  # +1 to -1
        col = interpolate_color(frac, (38, 38, 42), (229, 9, 20)) if frac >= 0 else interpolate_color(-frac, (38, 38, 42), (59, 130, 246))
        yy0 = int(ly0 + (ly1 - ly0) * k / steps)
        yy1 = int(ly0 + (ly1 - ly0) * (k + 1) / steps) + 1
        draw.rectangle([lx, yy0, lx + 24 * s, yy1], fill=col)
    draw.text((lx + 36 * s, ly0), "+1.0 (Pos)", font=load_font(11, bold=True), fill=TEXT, anchor="lm")
    draw.text((lx + 36 * s, (ly0 + ly1) // 2), "0.0", font=load_font(11), fill=MUTED, anchor="lm")
    draw.text((lx + 36 * s, ly1), "-1.0 (Neg)", font=load_font(11, bold=True), fill=TEXT, anchor="lm")

    draw_footer(draw, "10 • Correlation Analysis", w, h)
    return save_canvas(img, "10_correlation_heatmap.png", w, h)


def generate_all_charts() -> list[str]:
    df = pd.read_csv(CLEAN_PATH)
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(MODEL_RESULTS_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)

    paths = [
        chart_01_movies_vs_tv(summary),
        chart_02_content_by_year(summary),
        chart_03_top_genres(summary),
        chart_04_top_countries(summary),
        chart_05_rating_distribution(summary),
        chart_06_movie_duration(df, summary),
        chart_07_score_by_genre(summary),
        chart_08_prediction_models(results),
        chart_09_monthly_heatmap(summary),
        chart_10_correlation_heatmap(summary),
    ]
    return paths


def main() -> None:
    paths = generate_all_charts()
    print(f"Generated {len(paths)} PNG charts in {CHARTS_DIR}:")
    for p in paths:
        size_kb = os.path.getsize(p) / 1024
        print(f"  - {os.path.basename(p)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
