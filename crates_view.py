#!/usr/bin/env python3
"""
crates_view.py - interactive crate builder (objective 1.2)
===========================================================
Interactive UMAP of the COMBINED space (MERT mean + DSP with DSP emphasis):

  - Draw a lasso/box -> table highlights -> export M3U / Engine CSV.
  - COLOR BY dropdown: Tonality (Camelot, square=minor / circle=major),
    Genre, or any numeric column (4x4, BPM, Rating, ...). Numeric modes get a
    real viridis colorbar (top-right) instead of text labels.
  - HOVER shows the currently selected colour parameter's value for that track
    (not a fixed column).
  - PLAY: click the ▶ in front of a track name, OR click a point in the cloud.
    Bottom player has a progress bar + prev/next skip.
  - BACK-FILTER: per-column min-max range hides rows AND dims matching points in
    the cloud (same behaviour as the old t-SNE HTML).
  - Table shows a curated, readable set of DSP + reference columns (not the
    1000 abstract MERT columns). Star ratings come from Engine m.db.

Usage:
    uv run python crates_view.py
Output: analysis_output/crates.html
"""

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EMBED_CSV = Path("embeddings/embeddings_master.csv")
ANALYSED_DIR = Path("analysed_playlists")
GENRE_DIR = Path("playlists_to_analyse/B_GENRE")
OUT = Path("analysis_output/crates.html")
ENGINE_DB = Path.home() / "Music/Engine Library/Database2/m.db"

# features used to build the UMAP space
DSP_COLS = ["bpm", "four_on_floor", "sub_bass_ratio", "offbeat_index",
            "hf_ratio", "rms_mean", "bass_ratio", "syncopation"]

# ---- default table columns (shown by default; the rest are optional, tickable) ----
# (column, display label, human tooltip). chosen as a blend of genre-separating
# power (F-stat) + DJ usefulness.
TABLE_COLS = [
    ("key", "Key", "Musical key in Camelot notation (square=minor, circle=major)"),
    ("rating_stars", "Rating", "Your star rating from the Engine library (1-5)"),
    ("bpm", "BPM", "Tempo (beats per minute)"),
    ("four_on_floor", "4x4", "Steady 4/4 kick lock. High = club four-to-the-floor, low = breakbeat/off-grid"),
    ("offbeat_index", "Offbeat", "Energy on the 'and' between beats (skank / off-beat styles)"),
    ("onset_rate", "Rhythm", "Rhythmic density - transient events per second (groove intensity, e.g. busy 1/8 hats)"),
    ("bass_ratio", "Bass", "Bass dominance below 200 Hz"),
    ("sub_bass_ratio", "SubBass", "Sub energy below 60 Hz (808/dub vs mid-bass)"),
    ("rms_mean", "RMS", "Average loudness energy of the waveform"),
    ("rms_std", "RMS var", "Energy fluctuation over time = dynamic range (builds/drops vs steady)"),
    ("flux_mean", "Flux", "Spectral change frame-to-frame: rhythmic/spiky vs steady"),
    ("centroid_mean", "Brightness", "Brightness / clarity of the sound"),
    ("syncopation", "Sync", "Irregularity of the beat pattern. Low = straight grid, high = swung/broken"),
    ("attack_sharpness", "Attack", "Hardness of transient attacks (punchy kick vs smooth edges)"),
]

# optional columns offered as tickable extras (hidden unless checked)
EXTRA_COLS = [
    ("percussive_ratio", "Perc", "Drum/transient share vs pads/harmonic content (HPSS)"),
    ("hf_ratio", "HF", "Energy >= 6 kHz - hi-hat / shimmer layer"),
    ("low_mid_rumble", "Rumble", "Sustained non-percussive 100-200 Hz low-end/roll"),
    ("dynamic_range", "Dyn.range", "Loudness spread across track (builds/drops vs steady)"),
    ("swing", "Swing", "Average offset of hits from the metrical grid (shuffle)"),
    ("groove_stability", "GrooveStab", "Beat-grid timing consistency (machine-tight vs human/loose)"),
    ("mid_harmonic_ratio", "VocalTone", "Tonal share of the vocal band 300Hz-3kHz (melody/vocal proxy)"),
    ("spectral_flatness", "Flatness", "Noise-vs-tone ratio (airy/pad vs tonal)"),
    ("spectral_skewness", "Skew", "Brightness-distribution shape (skew)"),
    ("spectral_kurtosis", "Kurt", "Brightness-distribution shape (kurtosis / spikiness)"),
]

# full ordered column list (defaults first, then extras)
ALL_COLS = TABLE_COLS + EXTRA_COLS
DEFAULT_COL_IDS = {c for c, _, _ in TABLE_COLS}

# numeric columns usable for viridis colouring (defaults + extras)
COLOR_NUMERIC = [c for c, _, _ in ALL_COLS if c != "key"]

# short human-readable interpretation per column (header tooltip)
COL_TIPS = {c: tip for c, _, tip in ALL_COLS}

# short human-readable interpretation for each column (header tooltip)
COL_TIPS = {
    "rating_stars": "Your star rating from the Engine library (1-5)",
    "bpm": "Tempo (beats per minute)",
    "four_on_floor": "Steady 4/4 kick lock. High = club four-to-the-floor, low = breakbeat/off-grid",
    "offbeat_index": "Energy on the 'and' between beats (skank / off-beat styles)",
    "onset_rate": "Rhythmic density - transient events per second (groove intensity)",
    "bass_ratio": "Bass dominance below 200 Hz",
    "sub_bass_ratio": "Sub energy below 60 Hz (808/dub vs mid-bass)",
    "rms_mean": "Average loudness energy of the waveform",
    "rms_std": "Energy fluctuation over time = dynamic range (builds/drops vs steady)",
    "flux_mean": "Spectral change frame-to-frame: rhythmic/spiky vs steady",
    "centroid_mean": "Brightness / clarity of the sound",
    "syncopation": "Irregularity of the beat pattern. Low = straight grid, high = swung/broken",
    "key": "Musical key in Camelot notation (square=minor, circle=major)",
}

# Camelot wheel (Key -> {major, minor} -> Camelot notation)
CAMELOT = {
    "Ab": {"major": "4B", "minor": "1A"}, "A": {"major": "11B", "minor": "8A"},
    "Bb": {"major": "6B", "minor": "3A"}, "B": {"major": "1B", "minor": "10A"},
    "C": {"major": "8B", "minor": "5A"}, "C#": {"major": "12B", "minor": "9A"},
    "Db": {"major": "3B", "minor": "12A"}, "D": {"major": "10B", "minor": "7A"},
    "Eb": {"major": "5B", "minor": "2A"}, "E": {"major": "12B", "minor": "9A"},
    "F": {"major": "7B", "minor": "4A"}, "F#": {"major": "2B", "minor": "11A"},
    "Gb": {"major": "2B", "minor": "11A"}, "G": {"major": "9B", "minor": "6A"},
}
CAMELOT_COLORS = ["#e6194b", "#f0653a", "#ffb000", "#ffe119",
                  "#8cd14a", "#3cb44b", "#2ac4a7", "#20becf",
                  "#1f77d0", "#4b56e6", "#a656c0", "#f032a6"]
CAMELOT_RANK = {"A": 1, "B": 2}  # suffix A=minor, B=major positionally


def camelot_of(key, mode):
    key = str(key)
    mode = str(mode).lower()
    notat = CAMELOT.get(key, {}).get(mode)
    if not notat:
        return None
    num = int(notat[:-1])
    color = CAMELOT_COLORS[(num - 1) % 12]
    return notat, color


def norm(s):
    return str(s).strip().lower()


def load_engine_ratings():
    """Read star ratings (rating//20) from Engine m.db keyed by abs path."""
    if not ENGINE_DB.exists():
        print(f"[warn] Engine DB not found ({ENGINE_DB}) - no star ratings")
        return {}
    try:
        con = sqlite3.connect(str(ENGINE_DB))
        rows = con.execute("SELECT path, rating FROM Track").fetchall()
        con.close()
    except Exception as e:
        print(f"[warn] cannot read Engine ratings: {e}")
        return {}
    root = Path.home() / "Music"
    out = {}
    for path, rating in rows:
        if not path or not rating:
            continue
        if path.startswith(".."):
            full = (root / path.replace("../", "", 1)).resolve()
        elif not os.path.isabs(path):
            full = (root / path).resolve()
        else:
            full = Path(path)
        out[str(full)] = rating // 20
    return out


def load_intersection(top=None):
    emb = pd.read_csv(EMBED_CSV).copy()
    emb["_k"] = emb["Title"].map(norm) + "|" + emb["Artist"].map(norm)
    emb = emb.drop_duplicates(subset="_k", keep="first")

    hint = {}
    for p in GENRE_DIR.glob("*.csv"):
        g = p.stem.lower()
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        for _, r in d.iterrows():
            hint.setdefault((norm(r.get("Title", "")), norm(r.get("Artist", ""))), g)
    emb["genre_hint"] = emb.apply(
        lambda r: hint.get((norm(r.get("Title", "")), norm(r.get("Artist", ""))),
                           "<unlabeled>"), axis=1)

    frames = [pd.read_csv(f) for f in sorted(ANALYSED_DIR.glob("analysis_*.csv"))]
    ana = pd.concat(frames, ignore_index=True)
    ana["_k"] = ana["Title"].map(norm) + "|" + ana["Artist"].map(norm)
    ana = ana.drop_duplicates(subset="_k", keep="first")
    need = [c for c, _, _ in ALL_COLS] + DSP_COLS + ["mode"]
    need = list(dict.fromkeys([c for c in need if c != "rating_stars"]))
    emb = emb.merge(ana[["_k"] + need], on="_k", how="left")
    emb = emb.drop_duplicates(subset="file_path", keep="first")
    emb = emb[emb["bpm"].notna()].copy().reset_index(drop=True)

    ratings = load_engine_ratings()
    emb["rating_stars"] = emb["file_path"].map(lambda p: ratings.get(str(p), np.nan))
    if top:
        emb = emb.head(top)
    return emb


def build_features(df, dsp_weight):
    E = [c for c in df.columns if c.startswith("e_")]
    Xm = df[E].to_numpy(np.float32)
    Xm /= (np.linalg.norm(Xm, axis=1, keepdims=True) + 1e-9)
    Zd = df[DSP_COLS].to_numpy(np.float32).copy()
    mu = np.nanmean(Zd, axis=0)
    sd = np.nanstd(Zd, axis=0)
    sd[sd == 0] = 1.0
    Zd = np.nan_to_num((Zd - mu) / sd, nan=0.0) * np.sqrt(dsp_weight)
    return np.hstack([Xm, Zd])


def fmt(v):
    if v is None or (isinstance(v, float) and v != v):
        return ""
    if isinstance(v, float):
        return f"{round(v, 3)}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--dsp-weight", type=float, default=2.0)
    ap.add_argument("--n-neighbors", type=int, default=15)
    ap.add_argument("--min-dist", type=float, default=0.1)
    args = ap.parse_args()

    df = load_intersection(args.top)
    if len(df) < 20:
        sys.exit("Too few tracks")
    X = build_features(df, args.dsp_weight)
    print(f"{len(df)} tracks -> combined space {X.shape[1]}d")

    import umap
    import plotly.graph_objects as go
    import plotly.io as pio
    coords = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=args.min_dist,
                       n_components=2, metric="cosine", random_state=42
                       ).fit_transform(X)
    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]

    n = len(df)
    names = [f"{df['Artist'].iloc[i]} - {df['Title'].iloc[i]}" for i in range(n)]
    fpaths = [str(df['file_path'].iloc[i]) for i in range(n)]

    # per-track Camelot
    camelots, keycolors = [], []
    for i in range(n):
        r = camelot_of(df["key"].iloc[i], df["mode"].iloc[i])
        camelots.append(r[0] if r else "")
        keycolors.append(r[1] if r else "#4a4a4a")

    # genre colours (deterministic palette over unique genres)
    genres = sorted(set(df["genre_hint"]) - {"<unlabeled>"})
    _gp = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4",
           "#46f0f0", "#f032e6", "#bcf60c", "#fabebe", "#008080", "#e6beff",
           "#9a6324", "#800000", "#808000", "#ffd8b1", "#000075", "#aaffc3"]
    gcolor = {g: _gp[i % len(_gp)] for i, g in enumerate(genres)}
    genre_colors = df["genre_hint"].map(
        lambda g: gcolor[g] if g in gcolor else "#5a5a5a").tolist()

    # rating stars
    def stars(v):
        if isinstance(v, float) and v != v:
            return "·"
        return "★" * int(v) + "☆" * (5 - int(v))
    rating_str = [stars(df["rating_stars"].iloc[i]) for i in range(n)]
    rating_num = [float(df["rating_stars"].iloc[i]) if not (isinstance(df["rating_stars"].iloc[i], float) and df["rating_stars"].iloc[i] != df["rating_stars"].iloc[i]) else float("nan") for i in range(n)]

    # symbol per point (camelot: circle=major, square=minor)
    symbols = ["square" if str(df["mode"].iloc[i]).lower() == "minor" else "circle"
               for i in range(n)]

    # ---- colour channels ----
    # channel = {"kind": "cat", "color": [hex...], "hover": [str...]}
    #         or {"kind": "num", "values": [...], "cmin":, "cmax":, "hover":[...], "label":}
    channels = {}
    channels["camelot"] = {"kind": "cat", "color": keycolors,
                           "hover": [f"Key: {c}" if c else "Key: –" for c in camelots]}
    channels["genre"] = {"kind": "cat", "color": genre_colors,
                         "hover": df["genre_hint"].tolist()}
    for col in COLOR_NUMERIC:
        label = next(lbl for c, lbl, _ in ALL_COLS if c == col)
        vals = df[col].astype(float).values
        finite = vals[~np.isnan(vals)]
        # winsorize the colour scale so a few extreme outliers (e.g. offbeat
        # max ~20 vs p95 ~1.6) don't crush the viridis range into one colour
        if finite.size:
            q1, q3 = np.percentile(finite, 25), np.percentile(finite, 75)
            iqr = q3 - q1
            cmin = float(q1 - 1.5 * iqr)
            cmax = float(q3 + 1.5 * iqr)
        else:
            cmin, cmax = 0.0, 1.0
        if cmin == cmax:
            cmax = cmin + 1.0
        hov = []
        for i in range(n):
            v = df[col].iloc[i]
            if isinstance(v, float) and v != v:
                hov.append(f"{label}: –")
            else:
                hov.append(f"{label}: {fmt(v)}")
        channels[col] = {"kind": "num",
                         "values": [None if (isinstance(v, float) and v != v) else v
                                    for v in vals],
                         "cmin": cmin, "cmax": cmax, "hover": hov, "label": label}

    default_mode = "camelot"

    # ---- figure ----
    fig = go.Figure()
    # base hover uses camelot
    fig.add_trace(go.Scatter(
        x=df["x"].values, y=df["y"].values, mode="markers",
        text=names, customdata=np.arange(n),
        hovertext=[f"{names[i]}<br>{channels[default_mode]['hover'][i]}"
                   for i in range(n)],
        hoverinfo="text",
        marker=dict(size=5, opacity=0.8, color=channels[default_mode]["color"]),
    ))
    fig.update_layout(
        title="",
        template="plotly_dark", height=340, hovermode="closest",
        dragmode="select", selectdirection="any", showlegend=False,
        autosize=True, margin=dict(l=10, r=10, t=5, b=5))
    plot_html = pio.to_html(fig, include_plotlyjs="cdn", full_html=False,
                            config={"responsive": True})

    # ---- table ----
    thead_cells = ['<th class="playh"></th>', '<th class="nameh">Track</th>']
    for col, label, tip in ALL_COLS:
        thead_cells.append(
            f'<th class="numh on" data-col="{col}"'
            + (f' title="{tip}"' if tip else "")
            + f'>{label}</th>')
    thead = "".join(thead_cells)

    rows = []
    for i in range(n):
        fp = fpaths[i].replace('"', "&quot;")
        nm = names[i].replace('"', "&quot;")
        r = (f'<tr data-i="{i}" data-track="{nm}" data-fp="{fp}">'
             f'<td class="playbtn">▶</td><td class="tname">{nm}</td>')
        for col, _, _ in ALL_COLS:
            if col == "key":
                cam = camelots[i]
                bg = keycolors[i]
                r += f'<td class="keycell" data-col="{col}" style="background:{bg};color:#fff;font-weight:bold">{cam or "–"}</td>'
            elif col == "rating_stars":
                num = rating_num[i]
                r += (f'<td class="num" data-col="{col}" data-num="{num}">{rating_str[i]}</td>')
            else:
                v = df[col].iloc[i]
                r += f'<td class="num" data-col="{col}" data-num="{fmt(v)}">{fmt(v)}</td>'
        r += "</tr>"
        rows.append(r)
    tbody = "\n".join(rows)

    # colour-mode dropdown options (defaults + extras)
    opts = ["<option value=\"camelot\">Tonality</option>",
            "<option value=\"genre\">Genre</option>"]
    for col in COLOR_NUMERIC:
        label = next(lbl for c, lbl, _ in ALL_COLS if c == col)
        opts.append(f'<option value="{col}">{label}</option>')
    opts_html = "".join(opts)

    # column-checkbox markup (defaults on, extras off) for the "show cols" panel
    def col_row_html(col, label, tip, checked):
        chk = "checked" if checked else ""
        return (f'<label class="ccol" title="{tip if tip else ""}">'
                f'<input type="checkbox" data-col="{col}" {chk}> {label}</label>')
    col_rows = [col_row_html(c, l, t, c in DEFAULT_COL_IDS) for c, l, t in ALL_COLS]
    col_rows_html = "".join(col_rows)

    payload = {"channels": channels, "symbols": symbols, "camelot": camelots}
    # Browser JSON.parse rejects `NaN`/`Infinity` (it would kill the whole
    # script), so force them to JSON `null` (Plotly renders null as grey).
    # allow_nan=False makes us fail loudly if any non-finite float leaks here.
    payload = json.loads(json.dumps(payload, allow_nan=False))

    html = HTML_TEMPLATE
    html = html.replace("__PLOT__", plot_html)
    html = html.replace("__THEAD__", thead)
    html = html.replace("__TBODY__", tbody)
    html = html.replace("__OPTS__", opts_html)
    html = html.replace("__COLROWS__", col_rows_html)
    html = html.replace("__PAYLOAD__", json.dumps(payload))
    html = html.replace("__COLORHL__", "Tonality | Genre | 4x4 | BPM | Rating | ...")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"-> {OUT}")


# ----------------------------------------------------------------------------
# HTML/JS template - plain string, placeholders replaced above (no f-string).
# ----------------------------------------------------------------------------
HTML_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Crate Builder - combined</title>
<style>
*{box-sizing:border-box}
html,body{height:100%}
body{font-family:Arial,sans-serif;margin:0;background:#16161a;color:#ddd;overflow:hidden}
#top{display:flex;gap:10px;padding:8px 10px;height:100%}
#left{flex:1 1 auto;min-width:0;display:flex;flex-direction:column;gap:8px}
#plot{flex:0 0 auto;width:100%;min-width:0;max-width:100%;background:#101014;border:1px solid #26262c;border-radius:6px;overflow:hidden}
#plot .plotly-graph-div{width:100%!important;max-width:100%!important;left:0!important}
.scrolly{flex:1 1 auto;overflow:auto;border:1px solid #26262c;border-radius:6px}
table{border-collapse:collapse;width:100%;font-size:10.5px;background:#1d1d22}
th{background:#26303c;color:#fff;padding:4px 5px;position:sticky;top:0;cursor:pointer;font-size:10px;white-space:nowrap;border-bottom:1px solid #333}
th.numh input{width:44px;font-size:9px;padding:1px;border:none;border-radius:2px;background:#10151c;color:#ddd;display:block;margin-top:2px}
td{padding:3px 5px;border-bottom:1px solid #2a2a30;white-space:nowrap}
tr.sel{background:#3a2f1f!important}
tr.dim{opacity:.15}
tr.playing td{outline:2px solid #6cf;outline-offset:-2px}
.tname{max-width:260px;overflow:hidden;text-overflow:ellipsis}
.playbtn{cursor:pointer;color:#6cf;text-align:center;font-size:11px}
.keycell{text-align:center}
#right{flex:0 0 260px;display:flex;flex-direction:column;gap:8px;overflow-y:auto}
.panel{background:#101014;border:1px solid #26262c;border-radius:6px;padding:9px}
.panel h4{margin:0 0 7px;font-size:11px;color:#9db0c8;text-transform:uppercase;letter-spacing:.4px}
.ctl{display:block;width:100%;padding:5px;margin:3px 0;border-radius:4px;border:none;background:#222;color:#ddd;font-size:12px}
#colList{max-height:180px;overflow-y:auto}
.ccol{display:block;font-size:11.5px;color:#c6c6c6;padding:2px 0;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ccol:hover{color:#fff}
.ccol input{vertical-align:middle;margin-right:5px;accent-color:#3498db}
.ctl.btn{font-weight:bold;cursor:pointer;text-align:center}
#expSel{background:#9b59b6;color:#fff}
#expM3U{background:#3498db;color:#fff}
#expCSV{background:#27ae60;color:#fff}
#clear{background:#555;color:#fff}
#searchBox{width:100%}
.help{font-size:11px;color:#9aa;line-height:1.5}
#count{color:#8ac;font-size:12px;font-weight:bold}
#hp{font-size:11px;color:#888;margin-top:2px;word-break:break-word}
.player{display:flex;flex-direction:column;gap:7px}
#seekbar{width:100%;accent-color:#3498db;cursor:pointer}
.ptime{display:flex;justify-content:space-between;font-size:10.5px;color:#8ac}
#nowplaying{font-size:11px;color:#8ac;min-height:14px;word-break:break-all}
.playrow{display:flex;gap:6px}
.playrow button{flex:1;height:30px;border:none;border-radius:4px;background:#26303c;color:#fff;cursor:pointer;font-size:13px}
#playBtn{background:#26303c}
</style></head><body>
<div id="top">
  <div id="left">
    <div id="plot">__PLOT__</div>
    <div class="scrolly"><table id="trackTable">
      <thead><tr>__THEAD__</tr></thead>
      <tbody>__TBODY__</tbody></table></div>
  </div>

  <div id="right">
    <div class="panel">
      <h4>Color by</h4>
      <select id="colorMode" class="ctl">__OPTS__</select>
      <div id="hp">Hover a point or a row. Column filters: min-max range.</div>
    </div>

    <div class="panel">
      <h4>Find</h4>
      <input id="searchBox" class="ctl" placeholder="search track / key...">
      <button id="clear" class="ctl btn">✕ clear selection</button>
      <div id="count" class="ctl"></div>
    </div>

    <div class="panel">
      <h4>Columns</h4>
      <div id="colList">__COLROWS__</div>
    </div>

    <div class="panel">
      <h4>Export</h4>
      <button id="expSel" class="ctl btn" onclick="exportSel()">⬇ selection M3U</button>
      <button id="expM3U" class="ctl btn" onclick="exportM3U()">⬇ all visible M3U</button>
      <button id="expCSV" class="ctl btn" onclick="exportCSV()">⬇ visible CSV</button>
    </div>

    <div class="panel">
      <h4>Player</h4>
      <div class="player">
        <span id="nowplaying">—</span>
        <audio id="aud" preload="metadata" style="display:none"></audio>
        <button id="playBtn" class="ctl btn" style="background:#26303c" onclick="togglePlay()">▶ Play</button>
        <input id="seekbar" type="range" min="0" max="100" value="0" oninput="seekTo(event)">
        <div class="ptime"><span id="ctime">0:00</span><span id="dtime">0:00</span></div>
        <div class="playrow">
          <button onclick="stepPlay(-1)">⏮</button>
          <button onclick="stepPlay(1)">⏭</button>
        </div>
      </div>
    </div>

    <div class="panel help">
      Lasso/box over the map selects tracks → table highlights them.
      Click a point or ▶ to play. Hover shows the selected colour parameter.<br>
      Column header tooltip explains each metric.
    </div>
  </div>
</div>

<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
var P = JSON.parse(document.getElementById('payload').textContent);
var plotDiv = document.querySelector('.plotly-graph-div');
var audio = document.getElementById('aud');
var sel = new Set();            // selected track indices
var curMode = 'camelot';
var TRACKS = [];                // {i, row}
Array.prototype.forEach.call(document.querySelectorAll('#trackTable tbody tr'),
  function(r){ r.dataset.ni=Number(r.dataset.i); TRACKS.push({i:Number(r.dataset.i), row:r}); });

/* ---------- column visibility (checkboxes) ---------- */
function applyCols(){
  // which columns are checked
  var checked={};
  document.querySelectorAll('#colList input[type=checkbox]').forEach(function(cb){
    checked[cb.getAttribute('data-col')]=cb.checked;
  });
  // toggle the 2nd+ header cells and the matching body cell in every row
  var ths=document.querySelectorAll('#trackTable thead th[data-col]');
  ths.forEach(function(th){
    var col=th.getAttribute('data-col');
    var on=checked[col]!==false;
    th.style.display=on?'':'none';
    TRACKS.forEach(function(t){
      var td=t.row.querySelector('td[data-col="'+col+'"]');
      if(td) td.style.display=on?'':'none';
    });
  });
}
document.querySelectorAll('#colList input[type=checkbox]').forEach(function(cb){
  cb.addEventListener('change', applyCols);
});
applyCols();

/* ---------- colour mode ---------- */
function applyMode(mode){
  curMode = mode;
  var ch = P.channels[mode];
  var upd = {};
  if(ch.kind==='num'){
    upd['marker.color']=[ch.values];
    upd['marker.colorscale']='Viridis';
    upd['marker.showscale']=true;
    upd['marker.cmin']=[ch.cmin];
    upd['marker.cmax']=[ch.cmax];
    upd['marker.colorbar']=[{title:ch.label, thickness:12, outlinewidth:0}];
    setSymbols('circle');
  } else {
    upd['marker.color']=[ch.color];
    upd['marker.showscale']=false;
    upd['marker.colorbar']=[{title:''}];
    if(mode==='camelot') setSymbolsFromFlag(); else setSymbols('circle');
  }
  Plotly.restyle(plotDiv, upd);
  setHover();
  updateCount();
}
function setSymbols(sym){ Plotly.restyle(plotDiv, {'marker.symbol':[Array(TRACKS.length).fill(sym)]}); }
function setSymbolsFromFlag(){ Plotly.restyle(plotDiv, {'marker.symbol':[P.symbols]}); }
function setHover(){
  var ch = P.channels[curMode];
  var h = TRACKS.map(function(t,i){ return plotLabel(i)+'<br>'+ch.hover[i]; });
  Plotly.restyle(plotDiv, {'hovertext':[h]});
}
function plotLabel(i){ return plotDiv.data[0].text[i]; }
document.getElementById('colorMode').onchange=function(){ applyMode(this.value); };

/* ---------- selection ---------- */
plotDiv.on('plotly_selected', function(ev){
  sel.clear();
  if(ev && ev.points) ev.points.forEach(function(pt){ sel.add(pt.pointIndex); });
  refreshRows(); Plotly.restyle(plotDiv,{'marker.opacity':[opacityArray()]});
});
plotDiv.on('plotly_deselect', function(){ sel.clear(); refreshRows(); Plotly.restyle(plotDiv,{'marker.opacity':[opacityArray()]}); });
function refreshRows(){
  TRACKS.forEach(function(t){
    var s = sel.has(t.i);
    t.row.classList.toggle('sel', s);
    t.row.classList.toggle('dim', sel.size>0 && !s);
  });
  updateCount();
}
function opacityArray(){
  return TRACKS.map(function(t){
    if(t.row.style.display==='none') return 0.05;
    if(sel.size>0 && !sel.has(t.i)) return 0.10;
    return 0.8;
  });
}

/* ---------- playback ---------- */
// Prefer the local server's /audio endpoint (handles ALAC/AIFF -> mp3 via
// ffmpeg + HTTP Range). Fall back to file:// for plain mp3 when opened
// directly from disk.
var IS_HTTP = location.protocol.startsWith('http');
function audioURL(fp){
  if(IS_HTTP){ return 'audio?p='+encodeURIComponent(fp); }
  return 'file://'+fp;
}
/* custom (no native 3-dot menu/volume) player */
var seekDragging=false;
function togglePlay(){
  if(!audio.src){ if(TRACKS.length) playIndex(TRACKS[0].i); return; }
  if(audio.paused){ audio.play(); updatePlayBtn(); } else { audio.pause(); updatePlayBtn(); }
}
function updatePlayBtn(){
  var b=document.getElementById('playBtn');
  b.textContent = audio.paused ? '▶ Play' : '❚❚ Pause';
}
function seekTo(ev){
  if(!audio.duration) return;
  var p=parseFloat(ev.target.value)/100;
  audio.currentTime = p*audio.duration;
}
function fmtTime(s){ if(isNaN(s)) return '0:00'; var m=Math.floor(s/60), ss=Math.floor(s%60); return m+':'+(ss<10?'0':'')+ss; }
audio.addEventListener('timeupdate', function(){
  if(!audio.duration) return;
  var pct=audio.currentTime/audio.duration*100;
  if(!seekDragging) document.getElementById('seekbar').value=pct;
  document.getElementById('ctime').textContent=fmtTime(audio.currentTime);
  document.getElementById('dtime').textContent=fmtTime(audio.duration);
  updatePlayBtn();
});
audio.addEventListener('ended', function(){ stepPlay(1); });
document.getElementById('seekbar').addEventListener('input', function(){ seekDragging=true; });
document.getElementById('seekbar').addEventListener('change', function(){ seekDragging=false; });

function playIndex(i){
  var t = TRACKS[i]; if(!t) return;
  var fp = t.row.getAttribute('data-fp');
  audio.src = audioURL(fp);
  audio.play();
  updatePlayBtn();
  document.getElementById('nowplaying').textContent = t.row.getAttribute('data-track');
  TRACKS.forEach(function(x){ x.row.classList.remove('playing'); });
  t.row.classList.add('playing');
}
function markPlayingByRow(row){
  TRACKS.forEach(function(x){ x.row.classList.remove('playing'); });
  if(row) row.classList.add('playing');
}
function stepPlay(d){
  var cur=-1;
  TRACKS.forEach(function(t){ if(t.row.classList.contains('playing')) cur=t.i; });
  var orderIdx = TRACKS.map(function(t){return t.row.style.display==='none'?-1:t.i;})
                        .filter(function(x){return x>=0;});
  if(cur<0){ if(orderIdx.length) playByIndex(orderIdx[0]); return; }
  var k = orderIdx.indexOf(cur);
  var nxt = orderIdx[Math.min(orderIdx.length-1, Math.max(0, k+d))];
  playByIndex(nxt);
}
function playByIndex(i){ var t=TRACKS.find(function(x){return x.i===i;}); if(t){ playRow(t.row); } }
function playRow(row){ playIndex(row.dataset.ni); }

/* table row click: play, or select-toggle */
document.querySelector('#trackTable tbody').addEventListener('click', function(e){
  var btn = e.target.closest('.playbtn');
  if(btn){ var row=btn.closest('tr'); playRow(row); return; }
});

/* play from the cloud: click a point */
plotDiv.on('plotly_click', function(ev){
  if(ev && ev.points && ev.points.length){
    playIndex(ev.points[0].pointIndex);
  }
});

/* ---------- search + range filters ---------- */
document.getElementById('searchBox').addEventListener('keyup', applyFilters);

var filterInputs={};
document.querySelectorAll('#trackTable th.numh').forEach(function(th){
  var col=th.getAttribute('data-col');
  var inp=document.createElement('input');
  inp.placeholder='min-max';
  inp.setAttribute('data-col',col);
  inp.addEventListener('input', applyFilters);
  th.appendChild(inp);
  filterInputs[col]=inp;
  th.addEventListener('click', function(e){ if(e.target===inp) return; sortBy(col); });
});

function parseRange(s){
  s=s.trim(); if(!s) return null;
  var m=s.split('-');
  var lo=parseFloat(m[0]);
  var hi = m.length>1 ? (parseFloat(m[1])||Infinity) : (isNaN(lo)?NaN:lo);
  return isNaN(lo)?null:{lo:lo, hi:hi};
}
function inRange(v,r){ if(r==null) return true; var x=parseFloat(v); return !isNaN(x)&&x>=r.lo&&x<=r.hi; }
function applyFilters(){
  var q=(document.getElementById('searchBox').value||'').toUpperCase();
  TRACKS.forEach(function(t){
    var row=t.row;
    var hide = false;
    if(q){
      var track=(row.getAttribute('data-track')||'').toUpperCase();
      var key=row.querySelector('.keycell')?row.querySelector('.keycell').textContent:'';
      if(track.indexOf(q)<0 && key.toUpperCase().indexOf(q)<0) hide=true;
    }
    if(!hide){
      for(var col in filterInputs){
        var v=row.querySelector('td[data-col="'+col+'"]');
        if(!v) continue;
        if(!inRange(v.getAttribute('data-num'), parseRange(filterInputs[col].value))){ hide=true; break; }
      }
    }
    row.style.display = hide?'none':'';
  });
  Plotly.restyle(plotDiv,{'marker.opacity':[opacityArray()]});
  updateCount();
}

/* ---------- sorting (toggle asc/desc) ---------- */
var sortState={};
function sortBy(col){
  if(sortState.col!==col){ sortState={col:col,dir:1}; }
  else if(sortState.dir===1){ sortState.dir=-1; }
  else { sortState={col:col,dir:1}; }
  var tb=document.querySelector('#trackTable tbody');
  var arr=Array.from(tb.rows);
  arr.sort(function(a,b){
    var av=a.querySelector('td[data-col="'+col+'"]');
    var bv=b.querySelector('td[data-col="'+col+'"]');
    var an=av?av.getAttribute('data-num'):'', bn=bv?bv.getAttribute('data-num'):'';
    var mult=sortState.dir;
    if(an!==''&&bn!==''&&!isNaN(parseFloat(an))&&!isNaN(parseFloat(bn)))
      return (parseFloat(an)-parseFloat(bn))*mult;
    var ax=av?av.textContent:'', bx=bv?bv.textContent:'';
    return ax.localeCompare(bx)*mult;
  });
  arr.forEach(function(r){ tb.appendChild(r); });
}

/* ---------- exports ---------- */
function visibleRows(){ return TRACKS.filter(function(t){return t.row.style.display!=='none';}).map(function(t){return t.row;}); }
function exportRows(){ var s=visibleRows().filter(function(r){return r.classList.contains('sel');}); return s.length? s : visibleRows(); }
function m3uBody(rows){ return rows.map(function(r){ return '#EXTINF:-1,'+r.getAttribute('data-track')+'\\n'+r.getAttribute('data-fp')+'\\n'; }).join(''); }
function dl(name,c,type){ var b=new Blob([c],{type:type||'text/plain'});var a=document.createElement('a');a.href=URL.createObjectURL(b);a.download=name;document.body.appendChild(a);a.click();document.body.removeChild(a); }
function exportSel(){ dl('crate_'+Date.now()+'.m3u', '#EXTM3U\\n'+m3uBody(exportRows()).replace(/,/g,','), 'audio/x-mpegurl'); }
function exportM3U(){ dl('crate_'+Date.now()+'.m3u', '#EXTM3U\\n'+m3uBody(visibleRows()), 'audio/x-mpegurl'); }
function exportCSV(){
  var cols=Array.from(document.querySelectorAll('#trackTable thead th'))
    .filter(function(th){return th.getAttribute('data-col');})
    .map(function(th){return th.getAttribute('data-col');});
  function csvCell(s){return '"'+String(s).replace(/"/g,'""')+'"';}
  var hdr=['Artist - Title'].concat(cols.map(function(c){return dictCol(c);}));
  var csv=hdr.map(csvCell).join(',')+'\\n';
  exportRowsVisible().forEach(function(r){
    var vals=[csvCell(r.getAttribute('data-track'))];
    cols.forEach(function(c){ var td=r.querySelector('td[data-col="'+c+'"]'); vals.push(csvCell(td?td.textContent:'')); });
    csv+=vals.join(',')+'\\n';
  });
  dl('crate_'+Date.now()+'.csv',csv,'text/csv');
}
function exportRowsVisible(){ return visibleRows(); }
var COLMAP={'key':'Key','rating_stars':'Rating','bpm':'BPM','four_on_floor':'4x4','offbeat_index':'Offbeat','bass_ratio':'Bass','sub_bass_ratio':'SubBass','rms_mean':'RMS','rms_std':'RMS var','flux_mean':'Energy','centroid_mean':'Brightness','syncopation':'Sync'};
function dictCol(c){ return COLMAP[c]||c; }

function clearSel(){ sel.clear(); refreshRows(); Plotly.restyle(plotDiv,{'marker.opacity':[opacityArray()]}); window.Plotly.deselect(plotDiv); }
function updateCount(){
  var vis=TRACKS.filter(function(t){return t.row.style.display!=='none';}).length;
  document.getElementById('count').textContent = vis+' / '+TRACKS.length+' visible'+(sel.size? (' · '+sel.size+' selected'):'');
}
applyMode(curMode);

/* The plot is baked in at full content width before the layout constrains it,
   so re-measure it against the real container and let Plotly build a matching
   viewBox (otherwise the SVG keeps its full width and the right part clips). */
function resizePlot(){ if(window.Plotly && plotDiv) Plotly.Plots.resize(plotDiv); }
window.addEventListener('load', resizePlot);
window.addEventListener('resize', resizePlot);
/* also after fonts/layout settle */
setTimeout(resizePlot, 100);
setTimeout(resizePlot, 500);
</script>
</body></html>
"""


if __name__ == "__main__":
    main()
