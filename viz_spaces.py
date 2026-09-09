#!/usr/bin/env python3
"""
Visualize embedding/DSP spaces - 3 comparable interactive HTML maps
=================================================================
All three built on the SAME UMAP (cosine, n_neighbors=15) applied to three
different feature spaces, and coloured by genre_hint (from B_GENRE), so you
can see how (a) DSP, (b) MERT, (c) MERT+DSP separate your crates.

Outputs (interactive, open in browser):
    analysis_output/space_dsp.html
    analysis_output/space_mert.html
    analysis_output/space_combined.html

Usage:
    uv run python viz_spaces.py
    uv run python viz_spaces.py --top 300    # limit for faster iteration
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EMBED_CSV = Path("embeddings/embeddings_master.csv")
ANALYSED_DIR = Path("analysed_playlists")
OUT_DIR = Path("analysis_output")
TOOLTIP_COLS = ["bpm", "four_on_floor", "sub_bass_ratio", "offbeat_index",
                "hf_ratio", "rms_mean", "bass_ratio", "syncopation", "key", "mode"]


def norm(s):
    return str(s).strip().lower()


def load_merged(top=None):
    emb = pd.read_csv(EMBED_CSV)
    emb = emb.copy()
    emb["_k"] = emb["Title"].map(norm) + "|" + emb["Artist"].map(norm)

    # genre hint
    hint = {}
    for p in Path("playlists_to_analyse").rglob("*.csv"):
        if p.parent.name != "B_GENRE":
            continue
        g = p.stem.lower()
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        for _, r in d.iterrows():
            k = (norm(r.get("Title", "")), norm(r.get("Artist", "")))
            hint.setdefault(k, g)
    emb["genre_hint"] = emb.apply(lambda r: hint.get(
        (norm(r.get("Title", "")), norm(r.get("Artist", ""))), "<unlabeled>"), axis=1)

    # DSP merge
    frames = [pd.read_csv(f) for f in sorted(ANALYSED_DIR.glob("analysis_*.csv"))]
    if frames:
        ana = pd.concat(frames, ignore_index=True)
        ana["_k"] = ana["Title"].map(norm) + "|" + ana["Artist"].map(norm)
        ana = ana.drop_duplicates(subset="_k", keep="first")
        keep = [c for c in TOOLTIP_COLS if c in ana.columns]
        emb = emb.merge(ana[["_k"] + keep], on="_k", how="left")

    emb = emb.fillna({"bpm": -1, "four_on_floor": -1, "sub_bass_ratio": -1,
                      "offbeat_index": -1, "hf_ratio": -1, "rms_mean": -1,
                      "bass_ratio": -1, "syncopation": -1})
    if top:
        emb = emb.head(top)
    return emb.reset_index(drop=True)


def get_maps(df):
    E = [c for c in df.columns if c.startswith("e_")]
    S = [c for c in df.columns if c.startswith("s_")]
    Xe = df[E].to_numpy(np.float32)
    Xs = df[S].to_numpy(np.float32)
    Xe /= np.linalg.norm(Xe, axis=1, keepdims=True)
    Xs /= np.linalg.norm(Xs, axis=1, keepdims=True)
    X_combined = np.hstack([Xe, Xs])
    # DSP block: z-scored selected metrics; -1 / missing -> 0 (neutral)
    dsp_cols = ["bpm", "four_on_floor", "sub_bass_ratio", "offbeat_index",
                "hf_ratio", "rms_mean", "bass_ratio", "syncopation"]
    Z = df[dsp_cols].to_numpy(np.float32).copy()
    Z[Z == -1] = np.nan
    mu = np.nanmean(Z, axis=0)
    sd = np.nanstd(Z, axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    Z = np.nan_to_num(Z, nan=0.0)
    return Xe, X_combined, Z.astype(np.float32)


def main():
    global df
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--n-neighbors", type=int, default=15)
    ap.add_argument("--min-dist", type=float, default=0.1)
    ap.add_argument("--intersect", action="store_true",
                    help="keep only tracks that have DSP analysis (bpm present) - "
                         "i.e. the A_IMPORT + analysed intersection")
    args = ap.parse_args()

    print("Loading + merging...")
    df = load_merged(args.top)
    if args.intersect:
        n0 = len(df)
        df = df[df["bpm"] != -1].copy().reset_index(drop=True)
        print(f"--intersect: {n0} -> {len(df)} tracks (dropped {n0-len(df)} without DSP)")
        if len(df) < 20:
            sys.exit("Too few tracks after intersect.")
    Xe, Xc, Zd = get_maps(df)
    print(f"{len(df)} tracks; MERT {Xe.shape[1]}d, DSP {Zd.shape[1]}d")

    import umap
    import plotly.graph_objects as go
    import plotly.io as pio

    OUT_DIR.mkdir(exist_ok=True)
    genre_list = df["genre_hint"]
    # colour per unique genre
    genres = sorted(set(genre_list) - {"<unlabeled>"})
    palette = genre_list.map(lambda g: genres.index(g) if g != "<unlabeled>" else -1)
    names = genre_list.tolist()

    hover = [
        f"<b>{r['Artist']} - {r['Title']}</b><br>"
        f"genre: {r['genre_hint']}<br>"
        f"BPM {r['bpm']:.0f} · 4x4 {r['four_on_floor']:.2f} · sub {r['sub_bass_ratio']:.2f}<br>"
        f"offbeat {r['offbeat_index']:.2f} · hf {r['hf_ratio']:.3f} · rms {r['rms_mean']:.2f}"
        for _, r in df.iterrows()
    ]

    spaces = {
        "dsp": ("DSP metrics (32-col Phase-1 analysis)", Xe[:, :0], Zd),
        "mert": ("MERT embeddings (mean+std)", Xe, None),
        "combined": ("MERT + DSP combined", Xc, None),
    }
    # Note: 'dsp' needs special handling (no embedding), done below.
    spaces = {
        "dsp": Zd,
        "mert": Xc,
        "combined": np.hstack([Xc, Zd]),
    }
    labels = {
        "dsp": "DSP metrics (32-col Phase-1 analysis)",
        "mert": "MERT embeddings (mean+std)",
        "combined": "MERT + DSP combined",
    }

    print("\nReducing + plotting (this can take a minute)...")
    for key, X in spaces.items():
        # DSP-only: euclidean on scaled metrics feels better than cosine
        metric = "euclidean" if key == "dsp" else "cosine"
        reducer = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=args.min_dist,
                            n_components=2, metric=metric, random_state=42)
        coords = reducer.fit_transform(X)

        fig = go.Figure()
        # base scatter coloured by genre
        for gi, g in enumerate(genres + ["<unlabeled>"]):
            m = [i for i, nm in enumerate(names) if nm == g]
            if not m:
                continue
            fmt = dict(
                mode="markers", text=[hover[i] for i in m], hoverinfo="text",
                marker=dict(size=5, opacity=0.75),
                name=g if g != "<unlabeled>" else "unlabeled")
            if g == "<unlabeled>":
                fmt["marker"]["color"] = "rgba(180,180,180,0.5)"
                fmt["marker"]["symbol"] = "circle-open"
            else:
                fmt["marker"]["color"] = palette.iloc[m[0]]
            fig.add_trace(go.Scatter(
                x=coords[m, 0], y=coords[m, 1], **fmt))

        fig.update_layout(
            title=f"{labels[key]} — UMAP (n_neighbors={args.n_neighbors})",
            template="plotly_dark", height=850,
            hovermode="closest",
            legend=dict(x=1.02, y=1, font=dict(size=9)))
        out = OUT_DIR / f"space_{key}.html"
        pio.write_html(fig, str(out), auto_open=False)
        print(f"  -> {out}")

    print("\nDone. Open the three HTML files in a browser to compare.")


if __name__ == "__main__":
    main()
