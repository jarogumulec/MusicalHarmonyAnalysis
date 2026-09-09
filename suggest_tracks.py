#!/usr/bin/env python3
"""
suggest_tracks.py - "more like this crate" suggestions
=======================================================
For each B_GENRE playlist, fit a one-vs-rest logistic classifier on
(MERT mean + DSP, with a DSP emphasis) using that playlist's tracks as
positives and everything else as negatives. Then for every track -- including
ones NOT in any playlist -- output the top-N most likely new candidates
(tracks not already in that playlist) as an M3U:  <playlist>_suggested.m3u

Runtime usage (after the model is fitted once):
    uv run python suggest_tracks.py --top 10
      -> writes clusters/<genre>_suggested.m3u for each genre
    uv run python suggest_tracks.py --top 10 --genre "techno minimal"
      -> just one genre
    uv run python suggest_tracks.py --top 10 --dsp-weight 2   # default

The classifiers are learned from your genre playlists ONCE (calibration).
Placing a brand-new track later needs NO playlist - just its MERT+DSP features
(similar.py / viz_spaces can reuse the stored model or recompute locally).

Also writes a small reliability report (one-vs-rest AUC from CV) so you know
which genres you can trust.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

EMBED_CSV = Path("embeddings/embeddings_master.csv")
ANALYSED_DIR = Path("analysed_playlists")
B_GENRE = Path("playlists_to_analyse/B_GENRE")
OUT_DIR = Path("clusters")

DSP_COLS = ["bpm", "four_on_floor", "sub_bass_ratio", "offbeat_index",
            "hf_ratio", "rms_mean", "bass_ratio", "syncopation"]
MIN_GENRE_TRACKS = 8
# Confidence: only emit candidates above the probability threshold, but never
# fewer than MIN_EMIT per genre (so weak crates aren't empty, just thin).
CONF_BASE = 0.10
CONF_MIN = 0.03    # below this even 1 candidate is probably noise -> may emit 0
MIN_EMIT = 3


def norm(s):
    return str(s).strip().lower()


def load_intersection():
    emb = pd.read_csv(EMBED_CSV).copy()
    emb["_k"] = emb["Title"].map(norm) + "|" + emb["Artist"].map(norm)
    # genre hint
    hint = {}
    for p in B_GENRE.glob("*.csv"):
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
    # DSP merge
    frames = [pd.read_csv(f) for f in sorted(ANALYSED_DIR.glob("analysis_*.csv"))]
    ana = pd.concat(frames, ignore_index=True)
    ana["_k"] = ana["Title"].map(norm) + "|" + ana["Artist"].map(norm)
    ana = ana.drop_duplicates(subset="_k", keep="first")
    emb = emb.merge(ana[["_k"] + DSP_COLS], on="_k", how="left")
    # intersection: only tracks that actually have DSP analysis (merge leaves NaN)
    emb = emb[emb["bpm"].notna()].copy().reset_index(drop=True)
    return emb


def feature_matrices(df, dsp_weight):
    E = [c for c in df.columns if c.startswith("e_")]
    Xm = df[E].to_numpy(np.float32)
    Xm /= np.linalg.norm(Xm, axis=1, keepdims=True)
    Zd = df[DSP_COLS].to_numpy(np.float32).copy()
    mu = np.nanmean(Zd, axis=0)
    sd = np.nanstd(Zd, axis=0)
    sd[sd == 0] = 1.0
    Zd = np.nan_to_num((Zd - mu) / sd, nan=0.0)
    # DSP emphasis: scale so it has a larger voice (default x2)
    Zd = Zd * np.sqrt(dsp_weight)
    X = np.hstack([Xm, Zd])  # (n, 1024+8)
    return X, mu, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=10,
                    help="new candidates to suggest per genre")
    ap.add_argument("--dsp-weight", type=float, default=2.0,
                    help="DSP emphasis vs MERT (default 2.0 ~ 3:1 toward DSP)")
    ap.add_argument("--genre", help="limit to a single genre (file stem)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    es = load_intersection()
    print(f"Intersection tracks: {len(es)}")
    X, mu, sd = feature_matrices(es, args.dsp_weight)
    y_hint = es["genre_hint"].values

    genres = sorted(p.stem.lower() for p in B_GENRE.glob("*.csv"))
    if args.genre:
        genres = [args.genre.lower()]

    OUT_DIR.mkdir(exist_ok=True)
    reliability = []

    # Track how often each track is a top candidate across genres so we can
    # down-rank "globally similar" tracks that float to the top of many crates
    # (an artefact of a low-contrast embedding — see PROGRESS.md).
    top_hits = np.zeros(len(es), dtype=int)
    # First pass: fit per genre + compute AUC + candidate list + top_hits
    pass1 = {}  # g -> (n_pos, auc, cands)
    for g in genres:
        pos_mask = (y_hint == g)
        n_pos = int(pos_mask.sum())
        if n_pos < MIN_GENRE_TRACKS:
            reliability.append((g, n_pos, float("nan")))
            continue
        yb = pos_mask.astype(int)
        clf = LogisticRegression(max_iter=4000, C=1.0)
        try:
            skf = StratifiedKFold(5, shuffle=True, random_state=args.seed)
            p = cross_val_predict(clf, X, yb, cv=skf, method="predict_proba")[:, 1]
            auc = float(roc_auc_score(yb, p))
        except Exception:
            auc = float("nan")
        reliability.append((g, n_pos, auc))
        clf.fit(X, yb)
        proba = clf.predict_proba(X)[:, 1]
        # de-dup by physical path; keep (prob, index)
        seen = set()
        cands = []
        for i in np.argsort(-proba):
            if pos_mask[i]:
                continue
            if es.iloc[i]["file_path"] in seen:
                continue
            seen.add(es.iloc[i]["file_path"])
            cands.append((float(proba[i]), i))
        pass1[g] = (n_pos, auc, cands)
        for _, i in cands[:args.top]:
            top_hits[i] += 1

    # Second pass: filter "globally over-suggested" tracks, then output
    median_hits = float(np.median(top_hits[top_hits > 0])) if (top_hits > 0).any() else 0.0
    max_allow = max(2, int(median_hits * 2))
    print(f"\n[note] suppressing tracks suggested to {max_allow}+ crates "
          f"(over-frequent 'globally similar' artefact)")

    # Confidence threshold scales with reliability: weak genre => higher bar.
    # auc is 0.5 (random)..1; map to a threshold between CONF_MIN and CONF_BASE.
    def threshold(auc):
        if auc != auc or auc < 0.5:
            return 1.0  # unreliable -> essentially require(no) emission
        t = CONF_BASE - (auc - 0.75) * 0.5   # auc=0.75->0.10, auc=0.95->0.00 (floor)
        return max(CONF_MIN, min(CONF_BASE, t))

    # collect per-genre emission lists AFTER thresholding so we can report counts
    emissions = []
    for g, (n_pos, auc, cands) in pass1.items():
        filtered = [(pr, i) for pr, i in cands if top_hits[i] <= max_allow]
        thr = threshold(auc)
        above = [(pr, i) for pr, i in filtered if pr >= thr]
        # never fewer than MIN_EMIT (take the highest-prob ones regardless)
        picked = above if len(above) >= MIN_EMIT else filtered[:MIN_EMIT]
        picked = picked[:args.top] if args.top else picked
        emissions.append((g, n_pos, auc, thr, picked))

    for g, n_pos, auc, thr, cands in emissions:
        if not cands:
            print(f"\n[{g}]  n_seed={n_pos}  AUC={auc:.2f}  (no candidates above "
                  f"conf {thr:.2f})")
            # still write an (empty) m3u so absence is explicit
            (OUT_DIR / f"{g}_suggested.m3u").write_text("#EXTM3U\n")
            continue
        print(f"\n[{g}]  n_seed={n_pos}  AUC={auc:.2f}  conf≥{thr:.2f}")
        for pr, i in cands:
            r = es.iloc[i]
            dsp = " ".join(f"{c}:{r[c]:.2f}" for c in
                           ["bpm", "four_on_floor", "sub_bass_ratio", "offbeat_index"])
            print(f"   {pr:.3f}  {r['Artist'][:22]:<22} - {r['Title'][:32]:<32}  [{dsp}]")

        m3u = OUT_DIR / f"{g}_suggested.m3u"
        with open(m3u, "w") as f:
            f.write("#EXTM3U\n")
            for _, i in cands:
                r = es.iloc[i]
                f.write(f"#EXTINF:-1,{r['Artist']} - {r['Title']}\n{r['file_path']}\n")
        print(f"   -> {m3u}")

    # reliability summary
    print("\n" + "=" * 60)
    print("RELIABILITY (one-vs-rest AUC, 5-fold CV; 1.0=perfect, 0.5=random)")
    print("Higher = trust its 'new candidate' suggestions more.")
    for g, n, auc in sorted(reliability, key=lambda r: - (r[2] if r[2] == r[2] else -1)):
        note = "TOO FEW TRACKS" if n < MIN_GENRE_TRACKS or auc != auc else ""
        print(f"  {auc:.2f}  {g:<44} n={n:<4} {note}")

    # TODO: crates that would benefit from more seed tracks
    print("\n" + "=" * 60)
    print("TODO - crates needing more seed tracks to suggest reliably:")
    need = [(g, n) for g, n, auc in reliability if n < 25]
    need.sort(key=lambda t: t[1])
    if need:
        for g, n in need:
            print(f"  - {g}  ({n} track(s)) - add more tracks to improve predictions")
    else:
        print("  (none - all crates have >=25 tracks)")


if __name__ == "__main__":
    main()
