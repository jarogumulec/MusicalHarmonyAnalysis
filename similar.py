#!/usr/bin/env python3
"""
Nearest-neighbour "more like this" - Phase 4 (objective a)
==========================================================
Given seed track(s), rank every track in the library by cosine similarity
in the MERT embedding space (mean + std) and return the most similar -
INCLUDING tracks outside your genre playlists ("beyond the crates").

Also reports the DSP profile of the seeds vs. the neighbours so you can
see WHY they were chosen (BPM, energy, four_on_floor, key...).

Uses ONLY the existing embeddings_master.csv (no re-embedding).

Usage:
    uv run python similar.py --seed "Artist - Title" --top 15
    uv run python similar.py --genre "rychle noty" --top 15
    uv run python similar.py --seed "a" --seed "b" --top 20   # multi-seed = centroid
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EMBED_CSV = Path("embeddings/embeddings_master.csv")
ANALYSED_DIR = Path("analysed_playlists")
DSP_COLS = ["bpm", "rms_mean", "four_on_floor", "sub_bass_ratio", "offbeat_index",
            "onset_rate", "hf_ratio", "bass_ratio", "groove_stability", "syncopation"]


def norm(s):
    return str(s).strip().lower()


def load():
    emb = pd.read_csv(EMBED_CSV)
    E = [c for c in emb.columns if c.startswith("e_")]
    S = [c for c in emb.columns if c.startswith("s_")]
    # genre hint from B_GENRE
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
        (norm(r.get("Title", "")), norm(r.get("Artist", ""))), ""), axis=1)
    # DSP merge (proper merge on normalised Title+Artist key)
    emb = emb.copy()
    emb["_k"] = emb["Title"].map(norm) + "|" + emb["Artist"].map(norm)
    frames = [pd.read_csv(f) for f in sorted(ANALYSED_DIR.glob("analysis_*.csv"))]
    if frames:
        ana = pd.concat(frames, ignore_index=True)
        ana["_k"] = ana["Title"].map(norm) + "|" + ana["Artist"].map(norm)
        ana = ana.drop_duplicates(subset="_k", keep="first")
        keep_dsp = [c for c in DSP_COLS if c in ana.columns]
        emb = emb.merge(ana[["_k"] + keep_dsp], on="_k", how="left")
    return emb, E, S


def emb_matrix(emb, E, S, use_std=True):
    Xe = emb[E].to_numpy(np.float32)
    Xs = emb[S].to_numpy(np.float32) if use_std else np.zeros_like(Xe)
    X = np.hstack([Xe, Xs])
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def find_seed(emb, q):
    """Resolve 'q' to track index(es). Accepts 'Artist - Title', 'Title', or playlist name."""
    if "/" in q or ".csv" in q or q.lower() in {p.stem.lower() for p in Path("playlists_to_analyse/B_GENRE").glob("*.csv")}:
        # playlist by name
        p = Path("playlists_to_analyse/B_GENRE") / f"{q}.csv"
        try:
            d = pd.read_csv(p)
        except Exception:
            sys.exit(f"playlist not found: {q}")
        keys = {(norm(r.get("Title", "")), norm(r.get("Artist", ""))) for _, r in d.iterrows()}
        idx = [i for i, r in emb.iterrows()
               if (norm(r["Title"]), norm(r["Artist"])) in keys]
        return idx, f"playlist '{q}'"
    # Artist - Title
    if " - " in q:
        artist, title = q.split(" - ", 1)
        m = emb[(emb["Artist"].str.lower() == artist.strip().lower()) &
                (emb["Title"].str.lower() == title.strip().lower())]
    else:
        m = emb[emb["Title"].str.lower() == q.strip().lower()]
    if m.empty:
        sys.exit(f"No match for seed: {q}")
    return m.index.tolist(), m.iloc[0][["Artist", "Title"]].to_dict()


def dsp_prof(emb, idx):
    p = emb.loc[idx, DSP_COLS].mean(numeric_only=True)
    return {k: (float(v) if not pd.isna(v) else None) for k, v in p.items()}


def fmt(v):
    return f"{v:.0f}" if isinstance(v, float) and v == int(v) else (f"{v:.1f}" if isinstance(v, float) else v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", action="append", help="seed track 'Artist - Title' (repeatable)")
    ap.add_argument("--genre", help="seed = whole genre playlist (B_GENRE name)")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--no-std", action="store_true", help="ignore std half of embedding")
    ap.add_argument("--outside-only", action="store_true",
                    help="only show tracks NOT in any B_GENRE playlist")
    args = ap.parse_args()
    if not args.seed and not args.genre:
        sys.exit("need --seed or --genre")

    emb, E, S = load()
    X = emb_matrix(emb, E, S, not args.no_std)

    seed_idx = []
    seed_lbl = ""
    if args.genre:
        si, lbl = find_seed(emb, args.genre)
        seed_idx += si
        seed_lbl = lbl
    if args.seed:
        for q in args.seed:
            si, lbl = find_seed(emb, q)
            seed_idx += si
            seed_lbl += f" + {q}"

    seed_idx = list(dict.fromkeys(seed_idx))
    seed_vec = X[seed_idx].mean(axis=0)
    seed_vec = seed_vec / np.linalg.norm(seed_vec)

    sims = X @ seed_vec  # cosine (rows normalized)
    order = np.argsort(-sims)
    order = [i for i in order if i not in set(seed_idx)]

    seed_prof = dsp_prof(emb, seed_idx)
    print("=" * 70)
    print(f"SEED: {seed_lbl}  ({len(seed_idx)} track(s))")
    print(f"Seed DSP profile: " + ", ".join(f"{k}={fmt(v)}" for k, v in seed_prof.items() if v is not None))
    print("=" * 70)

    print(f"\nTop {args.top} most similar:")
    shown = 0
    for i in order:
        r = emb.iloc[i]
        if args.outside_only and r["genre_hint"]:
            continue
        prof = dsp_prof(emb, [i])
        label = f"[{r['genre_hint']}]" if r["genre_hint"] else "[OUTSIDE]"
        print(f"{shown+1:>2}. {r['Artist'][:24]:<24} - {r['Title'][:38]:<38} "
              f"{label:<30} sim={sims[i]:.3f} "
              f"bpm={fmt(prof['bpm']) if prof.get('bpm') else '?':<4} "
              f"4x4={fmt(prof['four_on_floor']) if prof.get('four_on_floor') else '?':<4}")
        shown += 1
        if shown >= args.top:
            break

    # M3U export of neighbours
    out = Path("clusters")
    out.mkdir(exist_ok=True)
    stem = "-".join(s.replace(" ", "_") for s in (args.seed or [args.genre or "seed"]))
    m3u = out / f"similar_{stem[:40]}.m3u"
    with open(m3u, "w") as f:
        f.write("#EXTM3U\n")
        wrote = 0
        for i in order:
            if args.outside_only and emb.iloc[i]["genre_hint"]:
                continue
            f.write(f"#EXTINF:-1,{emb.iloc[i]['Artist']} - {emb.iloc[i]['Title']}\n"
                    f"{emb.iloc[i]['file_path']}\n")
            wrote += 1
            if wrote >= args.top:
                break
    print(f"\nM3U -> {m3u} ({wrote} tracks)")


if __name__ == "__main__":
    main()
