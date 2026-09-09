#!/usr/bin/env python3
"""
Genre Clustering - Phase 3
==========================
Merges Phase 1 (DSP metrics) + Phase 2 (MERT embeddings) on Title+Artist,
reduces the embedding space with UMAP and clusters it (KMeans + HDBSCAN),
then VALIDATES clusters against the genre hints derived from playlist file
names (playlists_to_analyse/B_GENRE/<genre>.csv).

Key insight driving this phase (see memory): groove-defined genres (psy,
techno, dancehall) are separable by DSP metrics; timbre/culture-defined
genres (synthpop, electroclash...) are only separable in the MERT space.
The validation table below measures exactly that.

NO audio files and NO analysis CSVs are modified - outputs go to clusters/.

Usage:
    uv run python cluster_embeddings.py                    # interactive
    uv run python cluster_embeddings.py --method umap_kmeans --k 12
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EMBED_CSV = Path("embeddings/embeddings_master.csv")
ANALYSED_DIR = Path("analysed_playlists")
OUT_DIR = Path("clusters")


# -------------------------------------------------------------------
# Data loading & merge
# -------------------------------------------------------------------

def norm_key(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def load_merged() -> pd.DataFrame:
    if not EMBED_CSV.exists():
        sys.exit(f"Missing {EMBED_CSV} - run: uv run python embed_from_playlists.py")
    emb = pd.read_csv(EMBED_CSV)

    # All genre-hinting playlists: B_GENRE/<name>.csv -> name = genre hint
    hint = {}
    for p in Path("playlists_to_analyse").rglob("*.csv"):
        if p.parent.name != "B_GENRE":
            continue
        g = p.stem.lower()
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        for _, r in df.iterrows():
            key = (norm_key(pd.Series([r.get("Title", "")]))[0],
                   norm_key(pd.Series([r.get("Artist", "")]))[0])
            hint.setdefault(key, g)

    emb["genre_hint"] = emb.apply(
        lambda r: hint.get((str(r["Title"]).strip().lower(),
                            str(r["Artist"]).strip().lower()), ""), axis=1)

    # Phase 1: concat all analysis CSVs (keep first occurrence per track)
    frames = [pd.read_csv(f) for f in sorted(ANALYSED_DIR.glob("analysis_*.csv"))]
    if not frames:
        print("[WARN] no analysed_playlists/analysis_*.csv found - clustering on MERT only")
        ana = pd.DataFrame(columns=["Title", "Artist"])
    else:
        ana = pd.concat(frames, ignore_index=True)
        ana = ana[ana.get("Title", pd.Series(dtype=object)).notna()]
        ana = ana.drop_duplicates(subset=["Title", "Artist"], keep="first")

    for c in ("Title", "Artist"):
        emb["_k"] = norm_key(emb["Title"]) + "|" + norm_key(emb["Artist"])
        ana["_k"] = norm_key(ana["Title"]) + "|" + norm_key(ana["Artist"])
    merged = emb.merge(ana.drop(columns=["Title", "Artist", "#"], errors="ignore"),
                       on="_k", how="left")
    n_no_dsp = merged["bpm"].isna().sum() if "bpm" in merged else len(merged)
    print(f"Tracks embedded: {len(merged)}   (without Phase-1 metrics: {n_no_dsp})")
    print(f"With genre hint (from B_GENRE playlists): {(merged['genre_hint'] != '').sum()}")
    return merged


# -------------------------------------------------------------------
# Clustering
# -------------------------------------------------------------------

def get_embeddings(df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in df.columns if c.startswith("e_")]
    X = df[cols].to_numpy(dtype=np.float32)
    return X


def reduce_dims(X: np.ndarray, n_components: int = 2, n_neighbors: int = 15,
                min_dist: float = 0.1):
    import umap
    return umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                     n_components=n_components, metric="cosine",
                     random_state=42).fit_transform(X)


def cluster(Xr: np.ndarray, method: str, k: int) -> np.ndarray:
    if method == "umap_hdbscan":
        import hdbscan
        cl = hdbscan.HDBSCAN(min_cluster_size=8, min_samples=4,
                             metric="euclidean")
        return cl.fit_predict(Xr)
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Xr)


# -------------------------------------------------------------------
# Validation: cluster x genre_hint confusion
# -------------------------------------------------------------------

def validation_table(df: pd.DataFrame) -> str:
    sub = df[df["genre_hint"] != ""]
    if sub.empty:
        return "No genre hints available (no B_GENRE playlists matched)."
    ct = pd.crosstab(sub["genre_hint"], sub["cluster"])
    # purity: for each genre, fraction of its tracks in its dominant cluster
    purity = ct.max(axis=1) / ct.sum(axis=1)
    lines = ["Genre hint x cluster counts:", ct.to_string(), "",
             "Per-genre cluster purity (1.0 = genre fully inside one cluster):"]
    lines += [f"  {g:<40} {purity[g]:.2f}  ({ct.loc[g].sum()} tracks)"
              for g in purity.sort_values(ascending=False).index]
    return "\n".join(lines)


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Cluster MERT embeddings")
    ap.add_argument("--method", default="umap_kmeans",
                    choices=["umap_kmeans", "umap_hdbscan"])
    ap.add_argument("--k", type=int, default=0,
                    help="KMeans clusters (0 = ask / default 12)")
    ap.add_argument("--n-neighbors", type=int, default=15)
    ap.add_argument("--min-dist", type=float, default=0.1)
    args = ap.parse_args()

    print("=" * 60)
    print("GENRE CLUSTERING (Phase 3)")
    print("=" * 60)
    df = load_merged()
    X = get_embeddings(df)

    print(f"\nUMAP reduce {X.shape[1]}d -> 2d (n_neighbors={args.n_neighbors}, "
          f"min_dist={args.min_dist}) ...")
    Xr = reduce_dims(X, 2, args.n_neighbors, args.min_dist)

    k = args.k or 12
    print(f"Clustering ({args.method}, k={k}) ...")
    df["cluster"] = cluster(Xr, args.method, k)

    OUT_DIR.mkdir(exist_ok=True)
    stem = f"{args.method}_k{k}_nn{args.n_neighbors}"

    # per-genre-centroid projection table (embeddings averaged per genre)
    hint = df[df["genre_hint"] != ""]
    if not hint.empty:
        cent = (hint.groupby("genre_hint")[["e_" + str(i) for i in
                range(get_embeddings(hint).shape[1])]].mean())
        cent["n_tracks"] = hint.groupby("genre_hint").size()
        cent["cluster_mode"] = hint.groupby("genre_hint")["cluster"].agg(
            lambda s: s.mode().iat[0] if len(s.mode()) else -1)
        cent_path = OUT_DIR / f"genre_centroids_{stem}.csv"
        cent.reset_index().to_csv(cent_path, index=False)
        print(f"Genre centroid table -> {cent_path}")

    out = OUT_DIR / f"clusters_{stem}.csv"
    keep = [c for c in ["file_path", "Title", "Artist", "Album", "genre_hint",
                        "source_playlist", "key", "mode", "bpm", "rms_mean",
                        "bass_ratio", "onset_rate", "hf_ratio", "cluster"]
            if c in df.columns]
    df.assign(umap_x=Xr[:, 0], umap_y=Xr[:, 1])[keep].to_csv(out, index=False)
    print(f"Cluster table -> {out}")

    print("\n" + validation_table(df))

    # 2D plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(14, 10))
        sc = ax.scatter(Xr[:, 0], Xr[:, 1], c=df["cluster"], cmap="tab20",
                        s=18, alpha=0.85)
        hinted = (df["genre_hint"] != "").to_numpy()
        if hinted.any():
            # mark genre-hint tracks with black edges
            ax.scatter(Xr[hinted, 0], Xr[hinted, 1],
                       facecolors="none", edgecolors="k", s=40, linewidths=0.6,
                       label="genre hint (B_GENRE)")
            ax.legend()
        ax.set_title(f"MERT UMAP clusters ({args.method}, k={k}) - {len(df)} tracks")
        png = OUT_DIR / f"clusters_{stem}.png"
        fig.savefig(png, dpi=150, bbox_inches="tight")
        print(f"Plot -> {png}")
    except Exception as e:
        print(f"[WARN] plot failed: {e}")


if __name__ == "__main__":
    main()
