"""Build a standalone, zero-dependency interactive HTML dashboard.

Creates `dashboard/netflix_dashboard.html` which opens directly in any browser
(or deploys directly to GitHub Pages) with:
- Interactive filters (Content Type, Year Range, Country, Genre)
- Live KPI cards
- Crisp SVG charts (Trends, Top Genres, Top Countries, Rating Breakdown)
- ML Model Results table & Confusion Matrix
- Working Live IMDb Score & Hit Probability Predictor (uses trained weights!)
"""

from __future__ import annotations

import json
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "netflix_titles_cleaned.csv")
SUMMARY_PATH = os.path.join(BASE_DIR, "data", "processed", "analysis_summary.json")
MODELS_PATH = os.path.join(BASE_DIR, "models", "model_results.json")
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "trained_weights.json")
OUT_HTML = os.path.join(BASE_DIR, "dashboard", "netflix_dashboard.html")


def build_html_dashboard() -> str:
    df = pd.read_csv(CLEAN_PATH)
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(MODELS_PATH, "r", encoding="utf-8") as f:
        models = json.load(f)
    with open(WEIGHTS_PATH, "r", encoding="utf-8") as f:
        weights = json.load(f)

    # Compact records for client-side instant filtering (no external fetch required!)
    compact = df[["type", "year_added", "release_year", "primary_country", "primary_genre", "rating", "duration_num", "imdb_score", "popularity_score", "is_hit", "title"]].copy()
    records = compact.to_dict(orient="records")

    payload_json = json.dumps({
        "records": records,
        "summary": {
            "total": summary["total_titles"],
            "peak_year": summary["peak_year_added"],
            "peak_month": summary["peak_month"],
        },
        "models": models,
        "weights": weights,
    }, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Netflix Movie & TV Visualization Dashboard</title>
<style>
  :root {{
    --bg: #141414;
    --card: #1F1F1F;
    --card-2: #252525;
    --border: #303030;
    --text: #F5F5F5;
    --muted: #A3A3A3;
    --red: #E50914;
    --blue: #3B82F6;
    --green: #22C55E;
    --amber: #F59E0B;
    --teal: #14B8A6;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }}
  .topbar {{
    height: 4px;
    background: linear-gradient(90deg, #E50914 0%, #FF4D4D 50%, #B20710 100%);
  }}
  .container {{
    max-width: 1380px;
    margin: 0 auto;
    padding: 20px 26px 40px;
  }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 16px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 14px;
  }}
  .logo-badge {{
    background: var(--red);
    color: #fff;
    font-weight: 900;
    letter-spacing: 1.5px;
    padding: 6px 12px;
    border-radius: 5px;
    font-size: 16px;
  }}
  h1 {{ font-size: 24px; font-weight: 800; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-top: 2px; }}
  .tabs {{
    display: flex;
    gap: 8px;
  }}
  .tab-btn {{
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--muted);
    padding: 8px 16px;
    border-radius: 7px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: all .15s;
  }}
  .tab-btn.active {{
    background: var(--red);
    color: #fff;
    border-color: var(--red);
  }}
  .filters {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    margin: 18px 0;
  }}
  .filter-group label {{
    display: block;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: var(--muted);
    margin-bottom: 5px;
    font-weight: 700;
  }}
  select, input[type="number"], input[type="range"] {{
    width: 100%;
    background: #141414;
    border: 1px solid #3A3A3A;
    color: var(--text);
    padding: 7px 10px;
    border-radius: 6px;
    font-size: 13px;
  }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 12px;
    margin-bottom: 18px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--red);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi.blue {{ border-left-color: var(--blue); }}
  .kpi.green {{ border-left-color: var(--green); }}
  .kpi.amber {{ border-left-color: var(--amber); }}
  .kpi-label {{
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.7px;
    font-weight: 700;
  }}
  .kpi-val {{ font-size: 28px; font-weight: 800; margin: 4px 0 2px; }}
  .kpi-sub {{ font-size: 12px; color: #8A8A8A; }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 14px;
    margin-bottom: 14px;
  }}
  .grid-eq {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-bottom: 14px;
  }}
  .panel {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
  }}
  .panel h2 {{
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 4px;
  }}
  .panel .p-sub {{
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 12px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  th, td {{
    padding: 8px 10px;
    text-align: left;
    border-bottom: 1px solid var(--border);
  }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .5px; }}
  .bar-row {{
    display: grid;
    grid-template-columns: 165px 1fr 48px;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
    font-size: 12px;
  }}
  .bar-track {{
    background: #2C2C2C;
    border-radius: 4px;
    height: 14px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 4px;
    background: var(--red);
  }}
  .bar-fill.blue {{ background: var(--blue); }}
  .bar-fill.green {{ background: var(--green); }}
  .bar-fill.amber {{ background: var(--amber); }}
  .tab-section {{ display: none; }}
  .tab-section.active {{ display: block; }}
  .cm-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-top: 10px;
  }}
  .cm-cell {{
    border-radius: 8px;
    padding: 14px;
    text-align: center;
  }}
  .cm-num {{ font-size: 26px; font-weight: 800; }}
  .cm-lbl {{ font-size: 11px; color: #D4D4D4; text-transform: uppercase; letter-spacing: .5px; }}
  .pred-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-bottom: 16px;
  }}
  .pred-result {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 14px;
  }}
  footer {{
    margin-top: 20px;
    text-align: center;
    color: #737373;
    font-size: 12px;
  }}
</style>
</head>
<body>
<div class="topbar"></div>
<div class="container">
  <header>
    <div class="brand">
      <div class="logo-badge">NETFLIX</div>
      <div>
        <h1>Movies & TV Shows Visualization Dashboard</h1>
        <div class="subtitle">Data Cleaning • Exploratory Analysis • Prediction Models • Interactive Dashboard</div>
      </div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" data-tab="overview">Overview & Charts</button>
      <button class="tab-btn" data-tab="models">Prediction Models</button>
      <button class="tab-btn" data-tab="predictor">Live Predictor</button>
    </div>
  </header>

  <section id="tab-overview" class="tab-section active">
    <div class="filters">
      <div class="filter-group">
        <label>Content Type</label>
        <select id="f-type">
          <option value="ALL">All Types</option>
          <option value="Movie">Movies Only</option>
          <option value="TV Show">TV Shows Only</option>
        </select>
      </div>
      <div class="filter-group">
        <label>Year Added Range</label>
        <select id="f-year">
          <option value="ALL">All Years (2012–2025)</option>
          <option value="2020-2025">2020 – 2025</option>
          <option value="2016-2019">2016 – 2019</option>
          <option value="2012-2015">2012 – 2015</option>
        </select>
      </div>
      <div class="filter-group">
        <label>Primary Country</label>
        <select id="f-country"><option value="ALL">All Countries</option></select>
      </div>
      <div class="filter-group">
        <label>Primary Genre</label>
        <select id="f-genre"><option value="ALL">All Genres</option></select>
      </div>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="kpi-label">Total Titles</div><div class="kpi-val" id="k-total">-</div><div class="kpi-sub" id="k-total-sub">-</div></div>
      <div class="kpi"><div class="kpi-label">Movies</div><div class="kpi-val" id="k-movies">-</div><div class="kpi-sub" id="k-movies-sub">-</div></div>
      <div class="kpi blue"><div class="kpi-label">TV Shows</div><div class="kpi-val" id="k-tv">-</div><div class="kpi-sub" id="k-tv-sub">-</div></div>
      <div class="kpi green"><div class="kpi-label">Avg IMDb Score</div><div class="kpi-val" id="k-score">-</div><div class="kpi-sub" id="k-hit">-</div></div>
      <div class="kpi amber"><div class="kpi-label">Top Country</div><div class="kpi-val" id="k-country" style="font-size:21px;padding-top:5px;">-</div><div class="kpi-sub" id="k-genres">-</div></div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <h2>Content Added by Year</h2>
        <div class="p-sub">Movies (red) vs. TV Shows (blue) annual additions</div>
        <div id="chart-year"></div>
      </div>
      <div class="panel">
        <h2>Maturity Ratings Distribution</h2>
        <div class="p-sub">Title counts by content rating code</div>
        <div id="chart-ratings"></div>
      </div>
    </div>

    <div class="grid-eq">
      <div class="panel">
        <h2>Top 10 Primary Genres</h2>
        <div class="p-sub">Most frequent genres in current filter selection</div>
        <div id="chart-genres"></div>
      </div>
      <div class="panel">
        <h2>Top 10 Producing Countries</h2>
        <div class="p-sub">Leading countries in current filter selection</div>
        <div id="chart-countries"></div>
      </div>
    </div>
  </section>

  <section id="tab-models" class="tab-section">
    <div style="height:16px;"></div>
    <div class="grid-eq">
      <div class="panel">
        <h2>Regression Leaderboard (Predict IMDb Score)</h2>
        <div class="p-sub">80/20 Train/Test split • 33 engineered features</div>
        <table id="tbl-reg"><thead><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>R²</th></tr></thead><tbody></tbody></table>
      </div>
      <div class="panel">
        <h2>Classification Leaderboard (Hit ≥ 7.0)</h2>
        <div class="p-sub">Binary target predicting critically well-received titles</div>
        <table id="tbl-cls"><thead><tr><th>Model</th><th>Acc</th><th>Prec</th><th>Recall</th><th>F1</th></tr></thead><tbody></tbody></table>
      </div>
    </div>
    <div class="grid-2">
      <div class="panel">
        <h2>Top Predictive Features (Ridge Standardized Weights)</h2>
        <div class="p-sub">Positive features (green) lift predicted IMDb score; negative (red) pull it down</div>
        <div id="chart-feats"></div>
      </div>
      <div class="panel">
        <h2>Logistic Regression Confusion Matrix</h2>
        <div class="p-sub">Test set evaluation (n = 600)</div>
        <div class="cm-grid" id="cm-box"></div>
      </div>
    </div>
    <div class="panel">
      <h2>K-Means Content Segments (k = 5)</h2>
      <div class="p-sub">Unsupervised catalog segmentation based on IMDb score, popularity, release year, duration, genre count & votes</div>
      <table id="tbl-clusters"><thead><tr><th>Segment</th><th>Titles</th><th>Avg IMDb</th><th>Avg Pop.</th><th>Avg Year</th><th>TV Share</th><th>Top Genre</th></tr></thead><tbody></tbody></table>
    </div>
  </section>

  <section id="tab-predictor" class="tab-section">
    <div style="height:16px;"></div>
    <div class="panel">
      <h2>Live IMDb Score & Hit Probability Predictor</h2>
      <div class="p-sub">Runs the trained Ridge Regression & Logistic Regression models directly in your browser</div>
      <div class="pred-grid">
        <div class="filter-group"><label>Content Type</label><select id="p-type"><option>Movie</option><option>TV Show</option></select></div>
        <div class="filter-group"><label>Primary Genre</label><select id="p-genre"></select></div>
        <div class="filter-group"><label>Primary Country</label><select id="p-country"></select></div>
        <div class="filter-group"><label>Maturity Rating</label><select id="p-rating"></select></div>
        <div class="filter-group"><label>Release Year</label><input type="number" id="p-release" value="2023" min="1975" max="2025"></div>
        <div class="filter-group"><label>Year Added</label><input type="number" id="p-added" value="2024" min="2012" max="2025"></div>
        <div class="filter-group"><label id="p-dur-lbl">Duration (Minutes)</label><input type="number" id="p-dur" value="112" min="1" max="220"></div>
        <div class="filter-group"><label>Expected Votes</label><input type="number" id="p-votes" value="15000" min="100" max="500000"></div>
        <div class="filter-group"><label>Popularity Score (5–100)</label><input type="number" id="p-pop" value="72" min="5" max="100"></div>
      </div>
      <div class="pred-result">
        <div class="kpi"><div class="kpi-label">Predicted IMDb Score</div><div class="kpi-val" id="pr-score">-</div><div class="kpi-sub">Ridge Regression</div></div>
        <div class="kpi blue"><div class="kpi-label">Hit Probability (≥7.0)</div><div class="kpi-val" id="pr-prob">-</div><div class="kpi-sub">Logistic Classifier</div></div>
        <div class="kpi green" id="pr-verdict-card"><div class="kpi-label">Verdict</div><div class="kpi-val" id="pr-verdict" style="font-size:20px;padding-top:6px;">-</div><div class="kpi-sub">Decision threshold: 50%</div></div>
      </div>
    </div>
  </section>

  <footer>Netflix Movie Visualization Project • Self-contained HTML Dashboard • Synthetic Sample Dataset (n=3,000)</footer>
</div>

<script>
const DATA = {payload_json};
const recs = DATA.records;

function populateSelect(id, items) {{
  const el = document.getElementById(id);
  items.forEach(v => {{
    const o = document.createElement('option');
    o.value = v; o.textContent = v;
    el.appendChild(o);
  }});
}}

const countries = [...new Set(recs.map(r => r.primary_country).filter(c => c !== 'Unknown'))].sort();
const genres = [...new Set(recs.map(r => r.primary_genre))].sort();
populateSelect('f-country', countries);
populateSelect('f-genre', genres);
populateSelect('p-genre', DATA.weights.meta.top_genres);
populateSelect('p-country', DATA.weights.meta.top_countries);
populateSelect('p-rating', DATA.weights.meta.top_ratings);

function filtered() {{
  const t = document.getElementById('f-type').value;
  const yr = document.getElementById('f-year').value;
  const c = document.getElementById('f-country').value;
  const g = document.getElementById('f-genre').value;
  let [ymin, ymax] = [2000, 2030];
  if (yr !== 'ALL') {{ [ymin, ymax] = yr.split('-').map(Number); }}
  return recs.filter(r =>
    (t === 'ALL' || r.type === t) &&
    r.year_added >= ymin && r.year_added <= ymax &&
    (c === 'ALL' || r.primary_country === c) &&
    (g === 'ALL' || r.primary_genre === g)
  );
}}

function countMap(arr, key, exclude=[]) {{
  const m = {{}};
  arr.forEach(r => {{
    const v = r[key];
    if (!exclude.includes(v)) m[v] = (m[v] || 0) + 1;
  }});
  return Object.entries(m).sort((a,b) => b[1]-a[1]);
}}

function renderBars(elId, pairs, cls='') {{
  const el = document.getElementById(elId);
  if (!pairs.length) {{ el.innerHTML = '<div style="color:#777">No matching data</div>'; return; }}
  const mx = pairs[0][1];
  el.innerHTML = pairs.map(([k, v]) => `
    <div class="bar-row">
      <div style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${{k}}">${{k}}</div>
      <div class="bar-track"><div class="bar-fill ${{cls}}" style="width:${{(v/mx*100).toFixed(1)}}%"></div></div>
      <div style="text-align:right;font-weight:700;">${{v}}</div>
    </div>`).join('');
}}

function renderYearSVG(arr) {{
  const yrs = [];
  for (let y = 2012; y <= 2025; y++) yrs.push(y);
  const mv = yrs.map(y => arr.filter(r => r.year_added === y && r.type === 'Movie').length);
  const tv = yrs.map(y => arr.filter(r => r.year_added === y && r.type === 'TV Show').length);
  const mx = Math.max(10, ...mv, ...tv) * 1.15;
  const W = 680, H = 260, L = 42, R = 16, T = 18, B = 32;
  const pw = W - L - R, ph = H - T - B;
  const xp = i => L + (pw * i) / (yrs.length - 1);
  const yp = v => T + ph - (ph * v) / mx;
  const path = vals => vals.map((v, i) => `${{i===0?'M':'L'}}${{xp(i).toFixed(1)}},${{yp(v).toFixed(1)}}`).join(' ');
  let grid = '';
  for (let g = 0; g <= 4; g++) {{
    const val = Math.round(mx * g / 4);
    const yy = yp(val);
    grid += `<line x1="${{L}}" y1="${{yy}}" x2="${{W-R}}" y2="${{yy}}" stroke="#2E2E2E" stroke-width="1"/>`;
    grid += `<text x="${{L-8}}" y="${{yy+4}}" fill="#888" font-size="11" text-anchor="end">${{val}}</text>`;
  }}
  const xlabels = yrs.map((y, i) => i % 2 === 0 ? `<text x="${{xp(i)}}" y="${{H-10}}" fill="#999" font-size="11" text-anchor="middle">${{y}}</text>` : '').join('');
  const dotsM = mv.map((v, i) => `<circle cx="${{xp(i)}}" cy="${{yp(v)}}" r="3.5" fill="#E50914"><title>${{yrs[i]}} Movies: ${{v}}</title></circle>`).join('');
  const dotsT = tv.map((v, i) => `<circle cx="${{xp(i)}}" cy="${{yp(v)}}" r="3.5" fill="#3B82F6"><title>${{yrs[i]}} TV: ${{v}}</title></circle>`).join('');
  document.getElementById('chart-year').innerHTML = `
    <svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;">
      ${{grid}}
      <path d="${{path(mv)}}" fill="none" stroke="#E50914" stroke-width="2.8"/>
      <path d="${{path(tv)}}" fill="none" stroke="#3B82F6" stroke-width="2.8"/>
      ${{dotsM}}${{dotsT}}${{xlabels}}
    </svg>`;
}}

function updateOverview() {{
  const arr = filtered();
  const n = arr.length;
  const mv = arr.filter(r => r.type === 'Movie').length;
  const tv = n - mv;
  const avg = n ? (arr.reduce((s, r) => s + r.imdb_score, 0) / n).toFixed(2) : '0.00';
  const hit = n ? (arr.filter(r => r.is_hit === 1).length / n * 100).toFixed(1) : '0.0';
  const topC = countMap(arr, 'primary_country', ['Unknown'])[0];
  document.getElementById('k-total').textContent = n.toLocaleString();
  document.getElementById('k-total-sub').textContent = `${{recs.length.toLocaleString()}} total in catalog`;
  document.getElementById('k-movies').textContent = mv.toLocaleString();
  document.getElementById('k-movies-sub').textContent = `${{n ? (mv/n*100).toFixed(1) : 0}}% share`;
  document.getElementById('k-tv').textContent = tv.toLocaleString();
  document.getElementById('k-tv-sub').textContent = `${{n ? (tv/n*100).toFixed(1) : 0}}% share`;
  document.getElementById('k-score').textContent = avg;
  document.getElementById('k-hit').textContent = `Hit rate (≥7.0): ${{hit}}%`;
  document.getElementById('k-country').textContent = topC ? topC[0] : 'N/A';
  document.getElementById('k-genres').textContent = `${{new Set(arr.map(r => r.primary_genre)).size}} primary genres`;

  renderYearSVG(arr);
  renderBars('chart-ratings', countMap(arr, 'rating').slice(0, 8), 'amber');
  renderBars('chart-genres', countMap(arr, 'primary_genre').slice(0, 10), '');
  renderBars('chart-countries', countMap(arr, 'primary_country', ['Unknown']).slice(0, 10), 'blue');
}}

function renderModelsTab() {{
  const m = DATA.models;
  document.querySelector('#tbl-reg tbody').innerHTML = m.regression.map(r =>
    `<tr><td><b>${{r.model}}</b></td><td>${{r.rmse.toFixed(4)}}</td><td>${{r.mae.toFixed(4)}}</td><td style="color:${{r.r2>0.4?'#22C55E':'#A3A3A3'}};font-weight:700">${{r.r2.toFixed(4)}}</td></tr>`
  ).join('');
  document.querySelector('#tbl-cls tbody').innerHTML = m.classification.map(r =>
    `<tr><td><b>${{r.model}}</b></td><td>${{r.accuracy.toFixed(3)}}</td><td>${{r.precision.toFixed(3)}}</td><td>${{r.recall.toFixed(3)}}</td><td style="color:#E50914;font-weight:700">${{r.f1.toFixed(3)}}</td></tr>`
  ).join('');
  const maxW = Math.max(...m.top_features.slice(0, 10).map(f => f.abs_weight));
  document.getElementById('chart-feats').innerHTML = m.top_features.slice(0, 10).map(f => `
    <div class="bar-row" style="grid-template-columns:190px 1fr 60px;">
      <div>${{f.feature}}</div>
      <div class="bar-track"><div class="bar-fill ${{f.weight>=0?'green':''}}" style="width:${{(f.abs_weight/maxW*100).toFixed(1)}}%"></div></div>
      <div style="text-align:right;font-weight:700;color:${{f.weight>=0?'#22C55E':'#FF5A5F'}}">${{f.weight>=0?'+':''}}${{f.weight.toFixed(3)}}</div>
    </div>`).join('');
  const cm = m.classification[0].confusion_matrix;
  document.getElementById('cm-box').innerHTML = `
    <div class="cm-cell" style="background:#1E3A5F"><div class="cm-num">${{cm.tn}}</div><div class="cm-lbl">True Negative (TN)</div></div>
    <div class="cm-cell" style="background:#5C1D24"><div class="cm-num">${{cm.fp}}</div><div class="cm-lbl">False Positive (FP)</div></div>
    <div class="cm-cell" style="background:#5C1D24"><div class="cm-num">${{cm.fn}}</div><div class="cm-lbl">False Negative (FN)</div></div>
    <div class="cm-cell" style="background:#14532D"><div class="cm-num">${{cm.tp}}</div><div class="cm-lbl">True Positive (TP)</div></div>`;
  document.querySelector('#tbl-clusters tbody').innerHTML = m.clusters.map(c =>
    `<tr><td><b>${{c.name}}</b></td><td>${{c.count.toLocaleString()}}</td><td>${{c.avg_imdb}}</td><td>${{c.avg_popularity}}</td><td>${{c.avg_release_year}}</td><td>${{c.tv_share_pct}}%</td><td>${{c.top_genre}}</td></tr>`
  ).join('');
}}

function runPrediction() {{
  const w = DATA.weights;
  const type = document.getElementById('p-type').value;
  const isTv = type === 'TV Show' ? 1 : 0;
  document.getElementById('p-dur-lbl').textContent = isTv ? 'Number of Seasons' : 'Duration (Minutes)';
  const rel = Number(document.getElementById('p-release').value);
  const add = Math.max(rel, Number(document.getElementById('p-added').value));
  const dur = Number(document.getElementById('p-dur').value);
  const votes = Math.max(0, Number(document.getElementById('p-votes').value));
  const pop = Number(document.getElementById('p-pop').value);
  const genre = document.getElementById('p-genre').value;
  const country = document.getElementById('p-country').value;
  const rating = document.getElementById('p-rating').value;

  const x = [isTv, rel, add, isTv ? 0 : dur, isTv ? dur : 0, 2, Math.max(0, add - rel), Math.log1p(votes), pop];
  w.meta.top_genres.forEach(g => x.push(genre === g ? 1 : 0));
  w.meta.top_countries.forEach(c => x.push(country === c ? 1 : 0));
  w.meta.top_ratings.forEach(r => x.push(rating === r ? 1 : 0));

  let score = w.ridge_intercept;
  let logit = w.logistic_intercept;
  for (let i = 0; i < x.length; i++) {{
    const xs = (x[i] - w.scaler_mean[i]) / w.scaler_std[i];
    score += xs * w.ridge_weights[i];
    logit += xs * w.logistic_weights[i];
  }}
  score = Math.min(9.8, Math.max(2.0, score));
  const prob = 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, logit))));

  document.getElementById('pr-score').textContent = `${{score.toFixed(2)}} / 10`;
  document.getElementById('pr-prob').textContent = `${{(prob * 100).toFixed(1)}}%`;
  const vCard = document.getElementById('pr-verdict-card');
  const vTxt = document.getElementById('pr-verdict');
  if (prob >= 0.5) {{
    vCard.style.borderLeftColor = '#22C55E';
    vTxt.style.color = '#22C55E';
    vTxt.textContent = 'LIKELY HIT (≥ 7.0)';
  }} else {{
    vCard.style.borderLeftColor = '#F59E0B';
    vTxt.style.color = '#F59E0B';
    vTxt.textContent = 'BELOW HIT (< 7.0)';
  }}
}}

// Events
['f-type','f-year','f-country','f-genre'].forEach(id => document.getElementById(id).addEventListener('change', updateOverview));
['p-type','p-genre','p-country','p-rating','p-release','p-added','p-dur','p-votes','p-pop'].forEach(id => document.getElementById(id).addEventListener('input', runPrediction));
document.querySelectorAll('.tab-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-section').forEach(s => s.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
  }});
}});

updateOverview();
renderModelsTab();
runPrediction();
</script>
</body>
</html>"""

    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    return OUT_HTML


def main() -> None:
    path = build_html_dashboard()
    print(f"Built standalone interactive HTML dashboard: {path} ({os.path.getsize(path) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
