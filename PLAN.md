# Analysis v2 – Implementation Plan

Goal: make clustering reflect perceptual/DJ categories and be robust + fast.
Driven by: PCA (old `pca_analysis.py`, removed) and t-SNE on 12 hand DSP metrics both failed to separate genres. Root cause = weak feature substrate, not the embedding algorithm.

Feasibility verified on this machine (M1 Air 16GB):
- `umap-learn` already in deps (never actually called in code, only listed).
- `torch` + `transformers` installed; **MPS works**.
- ~~MERT-95M~~ → in the end **MERT-v1-330M on MPS**: 8×8 s windows ≈ 3 s/track →
  **1373 tracks ≈ 75–120 min** (measured smoke: 19 tracks/min with 6×5 s windows;
  full run with 8×8 s + std ~10–12/min). CPU stays ~30 %, ~3.5 GB RAM extra.
- Essentia here is ARM/dev build **without** `TensorflowPredictor` → Essentia genre/NN taggers unusable. Use HF MERT instead (also gives genre-ish signal).

## Status (2026-09-07)
- [x] **Phase 0+1** – `analyse_from_playlist.py`: thread pinning, 22 kHz chunked
  spectral pass, checkpointing/resume, 13 new metric columns. Full re-run in progress.
- [x] **Phase 2** – `embed_from_playlists.py`: MERT-330M, 8 windows × 8 s evenly
  spread, mean+std (1536-d), incremental `embeddings/embeddings_master.csv`,
  resumable, config-guard (`embeddings_config.json`) refuses mixed geometries.
  Playlist metadata incl. `genre_hint` (from `B_GENRE/` folder) carried along.
  Full run started 2026-09-07 evening.
- [ ] **Phase 3** – `cluster_embeddings.py` written (UMAP cosine → KMeans/HDBSCAN,
  cluster×genre_hint validation table + per-genre purity, genre centroid export,
  2-D plot). First real run after Phase 2 completes.
- [ ] **Phase 4** – nearest-neighbour "more like X" + unlabeled-cluster discovery.
- [ ] Optional external genre tags (Discogs etc.) → external CSV only, never MP3 tags.
- Dropped along the way: `dissonance`, `reverb_tail` (no cheap robust estimate);
  `VocalDetector` absent in this Essentia build → `mid_harmonic_ratio` as vocal proxy.
- Note: Phase 1 output CSVs have **no file paths**; join key for Phase 3 is
  `Title+Artist` (same as Phase 1's dedup). Embeddings CSV *does* carry `file_path`.
- Measured example (feature sanity-check, groove genres): psytrance =
  bass_ratio 0.77–0.86 + onset_rate 4.5–6 + hf_ratio ~0.01 → isolated island.
  Timbre/culture genres (synthpop/electroclash) indistinguishable by DSP → MERT's job.

## Guiding decisions (agreed)
- Add numeric groove/timbre/vocal/structure metrics (cheap, from waveform).
- **Drop key/mode from the clustering vector** (keep for Camelot colour layer only).
- Add learned **audio embeddings (MERT-95M)** as primary clustering substrate.
- **HDBSCAN** (auto-K, noise) + **UMAP** (better global structure than t-SNE) instead of t-SNE.
- **Weak multi-label supervision** from user's genre playlists in `playlists_to_analyse/B_GENRE/` (20 CSVs). Multi-label = a track repeated across playlists. Tracks with no playlist = unlabeled (that's the (b) "beyond playlists" signal).
- Two objectives: (a) nearest-neighbours to fill a crate, (b) discover structure beyond the given crates. Playlists calibrate, they don't cap the clustering.

## Directory additions (as built)
```
playlists_to_analyse/B_GENRE/   # INPUT: 20 genre-label CSVs (same Engine format)
embeddings/                      # OUTPUT: embeddings_master.csv + embeddings_config.json
clusters/                        # OUTPUT: cluster assignments, genre centroids, validation
```
`embeddings/`, `clusters/` in `.gitignore` (large generated data).
(Original sketch said `embedded/` + `labels/`; genre labels turned out to come
straight from B_GENRE folder names, so no separate labels file is built.)

## Phase 0 – Performance + durability (do first, benefits everything)
File: `analyse_from_playlist.py`
- Set `OMP_NUM_THREADS=1` (and friends) before imports → each worker uses 1 core; enables 6–7 stable workers instead of thrashing 4×N-threads.
- Resample to **22050 Hz** for the librosa spectral block (keep 44.1 for Essentia key/BPM, or 22.05 if quality ok). ~2× less STFT RAM.
- **Chunked spectral_features**: running mean/std/energy over 30 s blocks → RAM per worker drops to a fraction, kills swap stalls.
- `NUM_WORKERS` → configurable env `MH_WORKERS`, default `min(6, cpu)`.
- **Incremental save**: append to output CSV every ~25 finished tracks (survives crash/ctrl-C; today's 99% loss can't recur). Reuse existing resume-by-(Title,Artist) logic.
- Optional: try `RhythmExtractor2013` fast method first, `multifeature` only on low confidence.

## Phase 1 – New DSP metrics
File: `analyse_from_playlist.py` (`spectral_features`) + mirror in `analyse_music.py`.
Add columns (all cheap, derived from waveform/STFT/onsets/HPSS/chroma already computed):

Groove / rhythm (biggest missing signal):
- `four_on_floor` – kick-band energy aligned to beat grid vs between beats. High = 4/4 club styles, low = breakbeat/downtempo.
- `offbeat_index` – energy on off-beats (half-beats) in mid band → skank/off-beat styles.
- `sub_bass_ratio` – energy < 60 Hz (distinct from existing bass_ratio <200).
- `low_mid_rumble` – sustained (non-percussive) energy 100–200 Hz → drone/rolled techno character.
- `syncopation` – irregularity/entropy of inter-onset intervals.
- `swing` – mean onset offset from grid.

Timbre / FX:
- `spectral_skewness`, `spectral_kurtosis` – centroid-shape beyond mean.
- `spectral_flatness` – noisiness (textural/pad-heavy vs tonal).
- `dissonance` – harmonic clash score from chroma self-similarity / inharmonic energy.
- `reverb_tail` – decay time estimate (post-onset energy decay).

Vocal:
- `vocal_presence` – Essentia `VocalDetector` mean confidence (0..1).

Structure:
- `dynamic_range` – std/percentile spread of short-window RMS.
- `groove_stability` – std of beat period (low = machine-tight, high = loose/older).

## Phase 2 – Embeddings extractor
New file: `embed_audio.py`
- Input: same playlist CSV (paths) OR `analysed_playlists/analysis*.csv`.
- For each track: load at 24 kHz (MERT sr), take windows (full track chunked OR first/middle/last 60 s subsample — configurable, default subsample for speed).
- MERT-95M via `transformers` (`trust_remote_code=True`), `nnAudio`, MPS; mean-pool hidden → 1024-d vector per track (store per-window mean + std).
- **Cache** → `embedded/embeddings_<stem>.npz` (id list + matrix) so it computes once.
- Resume-safe, same worker/thread discipline.

## Phase 3 – Labels from genre playlists
New file: `build_labels.py`
- Read all CSVs in `playlists_to_analyse/B_GENRE/`. Genre = filename stem.
- Normalise (Title,Artist) key (lower/strip) across playlists and the main collection.
- Emit `labels/track_labels.csv`: one row per track, one column per genre (1/0), plus `in_any_playlist`.
- Report: coverage, multi-label counts, tracks only in B_GENRE not in collection (and vice versa).

## Phase 4 – Rebuilt clustering/exploration
New file: `explore_clusters.py` (replaces t-SNE role; keep old HTML table export idea)
- Feature space = MERT embeddings (primary) [+ optional z-scored DSP block concatenated, weightable].
- **No key/mode in vector.**
- **UMAP** → 2-D (and 3-D) coords. **HDBSCAN** on UMAP/embedding space → cluster id + noise.
- Colour points by: (i) HDBSCAN cluster, (ii) dominant genre playlist, (iii) Camelot (kept only as a colour option).
- Output `analysis_output/clusters.html` (Plotly, reuse existing sortable/filterable table + M3U/CSV export).
- Diagnostics: per-genre silhouette / purity, cluster↔crate overlap matrix.

## Phase 5 – Supervised helpers (objectives a + b)
New file: `train_tagger.py`
- Multi-label classifier (RandomForest or small MLP) on embeddings → per-genre probability for every track, incl. unlabeled.
- **(a)** For a chosen crate, rank unlabeled tracks by predicted probability = "more like this".
- **Nearest-neighbour search** in embedding space (cosine): "find more in the same box".
- **(b)** Report unlabeled clusters with no strong crate label = candidate new categories; expose centroid + nearest example tracks so user can name them.
- Feature-importance / probe: which Phase-1 DSP metrics best separate the crates → informs what to measure next.

## Docs
- README: public-language section for each new metric + embeddings/clustering method + how playlists are used (genre-agnostic wording). Add `embedded/`, `labels/` to structure. (Partially done this turn.)

## Order of work
0 → 1 → 2 → 3 → 4 → 5. After Phase 2 the "clustery nesedí" problem should visibly change; Phase 4/5 are where (a)/(b) pay off.

## Open items
- Re-run full DSP analysis (A_IMPORT) after Phase 0/1 so new columns exist (embeddings can run independently).
- Decide default embedding scope: full-track (~2.8 h) vs 60 s-subsample (~0.5 h). Recommend subsample first, full later if it earns it.
- `torch`/`transformers`/`nnAudio` should move from ad-hoc install into `pyproject.toml` deps when Phase 2 is committed.
