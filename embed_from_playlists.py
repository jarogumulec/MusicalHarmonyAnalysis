#!/usr/bin/env python3
"""
MERT Embeddings - Phase 2
=========================
Computes a per-track timbre embedding (768-dim) using MERT-v1-330M
(SSL music model) for every unique track referenced by the playlist CSVs
in playlists_to_analyse/ (recursive, includes B_GENRE/).

Design:
- Reads audio paths from the Engine DJ playlist CSVs (same sources as Phase 1).
- Embeds 6 windows of 5 s spread evenly over each track, averages the
  window vectors -> one row per track.
- Deduplicates by absolute file path across ALL playlists (a track present
  in mashups + genre playlists is embedded once).
- Writes embeddings/embeddings_master.csv incrementally (flushed after every
  track) -> fully resumable, interrupt any time and re-run.
- Keys: file_path + Title/Artist/Album + genre_hint (from B_GENRE folder).

Merge with Phase 1 analysis later on (Title+Artist), see cluster_embeddings.py.

Usage:
    uv run python embed_from_playlists.py            # full library
    uv run python embed_from_playlists.py --limit 20 # smoke test
    uv run python embed_from_playlists.py --device cpu
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import essentia.standard as es

# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

EMBED_SR = 24000            # MERT input sample rate
WINDOW_SEC = 8.0            # seconds per window (configurable --window-sec)
N_WINDOWS = 8               # windows spread evenly over the track (--windows)
WITH_STD = True             # also store per-track std across windows (--no-std off)
MODEL_ID = "m-a-p/MERT-v1-330M"
EMBED_DIR = Path("embeddings")
MASTER_CSV = EMBED_DIR / "embeddings_master.csv"
CONFIG_JSON = EMBED_DIR / "embeddings_config.json"
PLAYLISTS_DIR = Path("playlists_to_analyse")


# -------------------------------------------------------------------
# Playlist collection
# -------------------------------------------------------------------

def collect_tracks() -> list[dict]:
    """Read all playlist CSVs, return unique tracks (by absolute path)."""
    seen: dict[str, dict] = {}
    for csv_path in sorted(PLAYLISTS_DIR.rglob("*.csv")):
        genre_hint = csv_path.parent.name if csv_path.parent.name == "B_GENRE" else ""
        try:
            with open(csv_path, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    path = (row.get("File name") or "").strip()
                    if not path or "#history#" in path:
                        continue
                    if path in seen:
                        # Prefer a record that carries a genre hint
                        if genre_hint and not seen[path].get("genre_hint"):
                            seen[path]["genre_hint"] = genre_hint
                        continue
                    seen[path] = {
                        "file_path": path,
                        "Title": (row.get("Title") or "").strip(),
                        "Artist": (row.get("Artist") or "").strip(),
                        "Album": (row.get("Album") or "").strip(),
                        "genre_hint": genre_hint,
                        "source_playlist": csv_path.name,
                    }
        except Exception as e:
            print(f"  [WARN] could not read {csv_path}: {e}")
    return list(seen.values())


def load_done_paths(expected_config: dict) -> set[str]:
    """Paths already embedded (for resume).

    Refuses to resume if the existing file was produced with different
    embedding settings (different geometry = different vector space).
    """
    if not MASTER_CSV.exists():
        return set()

    import json
    if CONFIG_JSON.exists():
        try:
            old = json.loads(CONFIG_JSON.read_text())
        except Exception:
            old = None
        if old != expected_config:
            raise SystemExit(
                "Existing embeddings were computed with different settings:\n"
                f"  existing: {old}\n  requested: {expected_config}\n"
                "The vector geometry would differ - start fresh, e.g.:\n"
                "  mv embeddings/embeddings_master.csv embeddings/embeddings_v1.csv"
            )
    else:
        raise SystemExit(
            f"{MASTER_CSV} exists but {CONFIG_JSON} does not - cannot verify "
            "its settings. Move/delete the old file and re-run."
        )

    done = set()
    with open(MASTER_CSV, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row:
                done.add(row[0])
    return done


# -------------------------------------------------------------------
# Audio window extraction
# -------------------------------------------------------------------

def extract_windows(file_path: str) -> np.ndarray | None:
    """Load mono 24 kHz audio and return (N_WINDOWS, samples) float32."""
    audio = es.MonoLoader(filename=str(file_path), sampleRate=EMBED_SR)()
    y = np.asarray(audio, dtype=np.float32)
    win = int(WINDOW_SEC * EMBED_SR)
    total = len(y)
    if total < win:
        return None  # too short to embed
    # evenly spaced windows: centers at (i+0.5)/N of the track
    centers = ((np.arange(N_WINDOWS) + 0.5) / N_WINDOWS * total).astype(int)
    out = np.empty((N_WINDOWS, win), dtype=np.float32)
    for i, c in enumerate(centers):
        s = int(np.clip(c - win // 2, 0, total - win))
        out[i] = y[s:s + win]
    return out


# -------------------------------------------------------------------
# MERT model
# -------------------------------------------------------------------

def load_model(device: str):
    import torch
    from transformers import AutoModel, AutoFeatureExtractor

    # MERT ships custom modeling code -> trust_remote_code (non-interactive run)
    feature = AutoFeatureExtractor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True).to(device).eval()
    return model, feature, torch


def embed_windows(model, feature, torch, device: str, windows: np.ndarray,
                  with_std: bool = True):
    """Average-pool each window over time; return mean (and std across windows).

    The std vector encodes how much the track's character varies over time
    (flat groove vs. build/drop arrangement) - complementary to the mean.
    """
    vectors = []
    with torch.no_grad():
        for w in windows:
            inp = feature(w, sampling_rate=EMBED_SR, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            out = model(**inp).last_hidden_state[0]      # (T, 768)
            vectors.append(out.float().mean(dim=0))
    V = torch.stack(vectors)                             # (n_win, 768)
    mean = V.mean(dim=0)
    mean = torch.nn.functional.normalize(mean, dim=0)
    out = [mean]
    if with_std:
        out.append(V.std(dim=0))                         # variability over time
    return [t.cpu().numpy().astype(np.float32) for t in out]


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    global WINDOW_SEC, N_WINDOWS, WITH_STD
    ap = argparse.ArgumentParser(description="MERT embeddings for playlist library")
    ap.add_argument("--device", default=None, help="mps | cpu (default: mps if available)")
    ap.add_argument("--limit", type=int, default=0, help="embed at most N tracks (smoke test)")
    ap.add_argument("--windows", type=int, default=N_WINDOWS,
                    help=f"windows sampled per track (default {N_WINDOWS})")
    ap.add_argument("--window-sec", type=float, default=WINDOW_SEC,
                    help=f"seconds per window (default {WINDOW_SEC})")
    ap.add_argument("--no-std", action="store_true",
                    help="omit the across-window std vector (half output size)")
    args = ap.parse_args()

    N_WINDOWS = args.windows
    WINDOW_SEC = args.window_sec
    WITH_STD = not args.no_std

    import torch
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")

    config = {"model": MODEL_ID, "windows": N_WINDOWS, "window_sec": WINDOW_SEC,
              "with_std": WITH_STD}

    tracks = collect_tracks()
    done = load_done_paths(config)
    remaining = [t for t in tracks if t["file_path"] not in done]
    todo = remaining[:args.limit] if args.limit else remaining

    print("=" * 60)
    print("MERT EMBEDDINGS (Phase 2)")
    print("=" * 60)
    print(f"Device:        {device}")
    print(f"Unique tracks: {len(tracks)}")
    print(f"Already done:  {len(done)}")
    print(f"To embed now:  {len(todo)}" + (" (--limit)" if args.limit else ""))
    print(f"Windows:       {N_WINDOWS} x {WINDOW_SEC:.0f}s per track"
          f" ({N_WINDOWS * WINDOW_SEC:.0f}s audio/track)"
          + (", +std" if WITH_STD else ""))
    if not todo:
        print("Nothing to do.")
        return

    EMBED_DIR.mkdir(exist_ok=True)
    new_file = not MASTER_CSV.exists()
    n_dims = None

    print(f"\nLoading {MODEL_ID} ... (download once, ~1.3 GB)")
    model, feature, torch = load_model(device)
    n_dims = model.config.hidden_size
    print("Model ready.\n")

    fieldnames = (["file_path", "Title", "Artist", "Album", "genre_hint", "source_playlist"]
                  + [f"e_{i}" for i in range(n_dims)]
                  + ([f"s_{i}" for i in range(n_dims)] if WITH_STD else []))

    f_out = open(MASTER_CSV, "a", newline="", encoding="utf-8")
    writer = csv.writer(f_out)
    if new_file:
        writer.writerow(fieldnames)
        f_out.flush()
        CONFIG_JSON.write_text(__import__("json").dumps(config))

    t0 = time.time()
    errors = 0
    try:
        for i, t in enumerate(todo, 1):
            path = t["file_path"]
            try:
                windows = extract_windows(path)
                if windows is None:
                    raise RuntimeError("audio shorter than one window")
                vecs = embed_windows(model, feature, torch, device, windows, WITH_STD)
                writer.writerow([path, t["Title"], t["Artist"], t["Album"],
                                 t["genre_hint"], t["source_playlist"],
                                 *[f"{x:.5f}" for v in vecs for x in v]])
                f_out.flush()
            except Exception as e:
                errors += 1
                print(f"  [ERROR] {Path(path).name}: {e}")

            elapsed = time.time() - t0
            rate = i / elapsed if elapsed else 0
            eta = (len(todo) - i) / rate / 60 if rate else 0
            print(f"[{i}/{len(todo)}] {t['Title'][:50]:<50} "
                  f"{rate*60:.1f}/min  ETA {eta:.0f} min"
                  + ("  (err)" if errors else ""))
    except KeyboardInterrupt:
        print("\nInterrupted - progress saved, re-run to resume.")
    finally:
        f_out.close()

    print(f"\nDone. {len(todo)} processed, {errors} errors -> {MASTER_CSV}")


if __name__ == "__main__":
    main()
