# Analysis v2 – Progress log (changelog)

Living log of what was measured and decided during the MERT/DSP clustering work.
Complementary to `PLAN.md` (the implementation plan) — this records *results*, not plan.

## 2026-09-09 — MERT vs DSP: what actually separates your genres

### Context
- Phase 1 (DSP, 32 metrics) + Phase 2 (MERT-330M embeddings) are done.
- `embeddings_master.csv`: 1365 tracks, mean (e_) 1024d + std (s_) 1024d.
- DSP analysis (`analyse_from_playlist.py`) covers only `A_IMPORT.csv` → **1081 tracks**,
  so only the **intersection (~1086)** has both DSP and MERT.

### Diagnosis: the "2 clusters" artefact
- `space_dsp.html` / `space_combined.html` showed **just 2 extreme clusters**.
- Root cause: **279 tracks (from B_GENRE, not A_IMPORT) have NO DSP analysis** (bpm=-1).
  They were imputed to bpm=0 → after z-scoring that lands at **z=-8.55**, a massive
  outlier pile far from real music (z≈0). UMAP split that off as one "cluster".
  - confirmed: corr(umap-x, bpm-missing)=0.973; rightmost 12% = 97.5% missing.
- **Not** a DSP analysis bug (bpm_null=0, bpm_0=0, bpm<40=0 in the analyzed set).
- Fix: filter to the DSP∩MERT intersection (visualization `--intersect`, tools use it).

### Unsupervised clustering (HDBSCAN on UMAP 2D, on intersection, labeled only)
| space         | purity | noise |
|---------------|--------|-------|
| MERT (cos)    | 0.328  | 33%   |
| DSP (euclid)  | 0.258  | 26%   |
| MERT+DSP(cos) | 0.295  | 27%   |
→ unsupervised does **not** give clean genre clusters; MERT is best of the three but ~0.33.

### Supervised genre decodability (5-fold CV, logistic)
| space            | accuracy (random=0.053) |
|------------------|-------------------------|
| MERT mean        | 0.359                   |
| DSP (8d)         | 0.303                   |
| **MERT+DSP**     | **0.378** (best)        |
→ the combined space is the strongest supervised substrate — supports nearest-neighbour / multi-label over raw clustering.

### Per-genre reliability (one-vs-rest AUC, 5-fold CV)
Higher AUC = prediction of NEW candidates for that genre is more trustworthy.
| genre                                     | n  | MERT | DSP | BOTH |
|-------------------------------------------|----|------|-----|------|
| techno new hard                           | 39 | 0.89 | 0.92| 0.93 |
| psy                                       | 16 | 0.81 | 0.89| 0.90 |
| mashup_krutor elektro mixable             | 39 | 0.91 | 0.84| 0.87 |
| mashup_party_unmixable                    | 59 | 0.86 | 0.83| 0.86 |
| electroclash hi nrg mexican indie         | 10 | 0.87 | 0.83| 0.84 |
| techno minimal                            | 31 | 0.79 | 0.83| 0.84 |
| dancehall                                 | 25 | 0.86 | 0.83| 0.83 |
| mashup mixable                           |178 | 0.82 | 0.74| 0.82 |
| deep and slow w beat                      | 28 | 0.77 | 0.78| 0.78 |
| broken                                    | 56 | 0.82 | 0.71| 0.77 |
| samples                                   | 21 | 0.83 | 0.76| 0.76 |
| molokohouse                               | 88 | 0.78 | 0.73| 0.76 |
| dub trek                                  | 20 | 0.75 | 0.74| 0.75 |
| mashups                                   | 15 | 0.64 | 0.72| 0.72 |
| oldies                                    | 17 | 0.73 | 0.69| 0.71 |
| electropop softdance mixable              | 76 | 0.70 | 0.68| 0.71 |
| vitalic-like not electrohouse             | 49 | 0.66 | 0.69| 0.70 |
| dark pertub like but not techno           | 21 | 0.84 | 0.55| 0.64 |
| elektrohouse vesele                       | 66 | 0.66 | 0.62| 0.64 |
| odlozil jsem si cesky hity na poz. hodinu |  4 | 0.48 | 0.48| 0.47 |  ← too few
| rychle noty                               |  1 |  nan | nan |  nan |  ← too few

**Practical reading:**
- **Trust** new-candidate suggestions for: techno new hard, psy, mashup_krutor,
  mashup_party, electroclash, techno minimal, dancehall (AUC ≥ 0.83).
- **With caution:** deep/slow, broken, samples, molokohouse, dub trek, oldies,
  electropop, vitalic (0.70–0.78).
- **Don't rely** on: elektrohouse vesele, dark pertub, and the tiny playlists
  (odložil jsem si, rychle noty) — insufficient data to predict new candidates.

### Groove vs timbre (matches the design memory)
- DSP is strong for **groove** genres (techno new hard DSP 0.92 > MERT 0.89;
  psy DSP 0.89 > MERT 0.81).
- MERT is strong for **timbre/culture** genres (broken MERT 0.82 > DSP 0.71;
  electroclash MERT 0.87 ≈ DSP 0.83; molokohouse MERT 0.78 > DSP 0.73).
- Combined (BOTH) is most robust overall — the final recommendation.

### DSP weight amplification
- Scaling the DSP block by √{2,3,4} barely affects mean AUC (0.780→0.778).
  Logistic already finds the right per-feature weight; manual amplification just
  nudges emphasis. Default `--dsp-weight 2` gives DSP a slight groove-side bias
  without hurting discrimination.

### std-vector decision
- The MERT **std** half (s_*, 1024d) does not help clustering (mean+std cos →
  degenerate single blob; z-scored same purity as mean). **Drop std** from the
  vector. Use **mean (e_*) only** (=1024 implicit → but with DSP nudge).

## Decisions locked in
- Work with existing `embeddings_master.csv` — **no re-embedding** (user request).
- Use only the DSP∩MERT intersection for combined analysis (no missing-data pollution).
- For "suggest new tracks" → **supervised-style per-genre scoring** (`similar.py`
  already does nearest-neighbour; extend to MERT+DSP with dsp-weight).
- **No playlists required at runtime** — playlists only *calibrate* (derive labels for
  learning), never a runtime input. New tracks are placed from their features alone.
- Genre labels never written to MP3 tags (see `genre-metadata-rules` memory).

## 2026-09-09 (later) — suggest_tracks.py: per-genre "new candidate" suggestions

Built `suggest_tracks.py` (strategy B / user choice): for each B_GENRE playlist,
a one-vs-rest logistic on **(MERT mean + DSP, --dsp-weight 2)** classifies every
track and emits the top-N NEW candidates (not already in that playlist) as
`clusters/<genre>_suggested.m3u`.

### Design decisions (from the conversation)
- **DSP weight**: model auto-weights features; manual amplification barely changes
  AUC (0.780→0.778 for x2–x4). Default `--dsp-weight 2` = mild DSP emphasis
  (user wanted "3:1 toward DSP"); harmless to discrimination.
- **No runtime playlists needed**: classifiers are learned ONCE from genre crates
  (calibration). A brand-new track is placed from its MERT+DSP features alone —
  no playlist required later. (User's key constraint.)
- **std dropped** from vector (kept mean only).
- **Dedup** by physical file_path per genre; **globally-over-suggested** tracks
  (top of many crates — a low-contrast-embedding artefact, e.g. M.O.O.N. "Alicia")
  suppressed via a top_hits cap.

### Verified run (all genres, top 5, dsp-weight 2)
- Generates 19 `_suggested.m3u`; skips 2 tiny crates (odlozil jsem si n=4,
  rychle noty n=1 — below MIN_GENRE_TRACKS=8), correctly flagged "TOO FEW TRACKS"
  → unusable for prediction (matches the AUC table).
- Sanity-checked: techno new hard → Slam, Charlotte de Witte, Nina Kraviz;
  vitalic-like → GosT/Perturbator, Roberto Molinaro, Data; psy → high-energy.

### Standalone reliability table (one-vs-rest AUC, 5-fold CV, on intersection)
| trust tier | genres (AUC) |
|---|---|
| high (≥0.85) | techno new hard 0.93, psy 0.91, mashup_krutor 0.89, electroclash 0.87, dancehall 0.85, mashup_party 0.85, techno minimal 0.85 |
| med (0.75–0.84) | mashup mixable 0.83, oldies 0.76, samples 0.75, deep&slow 0.75, dub trek 0.74, broken 0.73 |
| low (0.70–0.74) | molokohouse 0.72, vitalic 0.72, mashups 0.70 |
| weak (<0.70) | electropop 0.66, elektrohouse vesele 0.65, dark pertub 0.62 |
| untrustworthy | odlozil jsem si (n=4), rychle noty (n=1) — not enough data |

**Many of the "low/weak" crates still surfaced musically-sensible suggestions**
(e.g. vitalic→GosT/Perturbator) — treat AUC as a *guidance*, not a hard veto.

### GUI / next options (deferred, user picked CLI-first)
- (b) = done (M3U per genre). (a) HTML lasso-select-over-clusters like the old
  `clustering_analysis.py` remains an option later for c1.2/mixing crates.

## 2026-09-09 (next) — crates_view.py + confidence threshold + TODO

### crates_view.py (objective 1.2, interactive crate builder)
- New HTML `analysis_output/crates.html` that RESTORES the old t-SNE lasso workflow
  but on the COMBINED MERT+DSP space (`--dsp-weight 2`).
- Lasso/box select over the UMAP scatter → highlights matching rows in a table →
  Export M3U / Engine CSV (selection, all-visible, or got a "export selection").
- Table shows curated DSP + reference columns (BPM, Key, Mode, 4x4, Offbeat,
  SubBass, Bass, Onset, HF, RMS) — NOT the 1000 abstract MERT columns.
- Colour = genre_hint; unlabeled = grey open rings.
- Full library (1086 intersection tracks).

### suggest_tracks.py — confidence threshold (user's choice B)
- Each genre now emits candidates above a probability threshold that scales with
  the genre's reliability: strong AUC → low bar (more suggestions), weak AUC →
  higher bar (less noise). Verified:
  - techno minimal (0.85) → conf≥0.05; techno new hard (0.93) → conf≥0.03;
    vitalic (0.72) → conf≥0.10.
- Kept the "globally-over-suggested" suppression (e.g. M.O.O.N., Ellen Allien
  "Flying Objects" appear in many crates → down-ranked).

### TODO - crates that need more seed tracks
From `suggest_tracks.py` TODO report: rychle noty (1), odlozil jsem si (4),
electroclash (10), mashups (15), psy (16), oldies (17), dub trek (20),
dark pertub (21), samples (21). User will add tracks manually for re-training;
odlozil jsem si intentionally skipped, rychle noty left as TODO.

## 2026-09-09 — crates.html fixes (browser testing)
- **NaN in payload crashed whole script**: 22 unrated tracks put `NaN` in the
  `rating_stars` colour channel; Python `json.dumps` emits bare `NaN`, which a
  browser's `JSON.parse` **rejects** → every handler died (colour, play, filter,
  lasso, sort) at once. Fix: `allow_nan=False` + explicit `None` fills → JSON `null`.
- **Filter dim didn't reach the cloud**: `Plotly.restyle(gd, {'marker.opacity': arr})`
  with a *bare* array is treated by Plotly as a scalar and ignored. Per-point opacity
  needs the **wrapped** form `{'marker.opacity': [arr]}` (verified headless in Chrome).
- **Playback codec**: browser `<audio>` cannot decode **ALAC** (`.m4a`) or AIFF.
  Only ~60% of a typical lossless-heavy library is plain `.mp3`. Built
  `serve_crates.py` (tiny local server) that serves the HTML + transcodes
  ALAC/AIFF→mp3 via ffmpeg once (cached to `analysis_output/audio_cache`), with
  HTTP Range so seeking/progress bar work. JS routes to `/audio?p=<path>` over HTTP,
  falls back to `file://` for mp3 when opened from disk.

## 2026-09-09 — README restructure + crates UI overhaul
- README: folded the "Extended Feature Set (v2)" tables into the single
  "Analyzed Audio Parameters" section (energy / rhythm & groove / timbre /
  tonality at-a-glance table + detailed reference). Added **groove vs timbre**
  MERT motivation (psy/techno → DSP catches it; electroclash/synthpop → needs MERT).
  Merged Category-Based Grouping to include v2 metrics. TODO: removed Camelot
  (done), DJ Energy Index (adds little), Advanced Visualization (done); kept
  Transition Compatibility.
- crates UI: removed the UMAP title + moved controls/help/export/player into a
  right sidebar (frees vertical space, player shrunk into sidebar). Column header
  tooltips = human interpretation. Added `onset_rate` column. **Rating now sorts**
  lo→hi / hi→lo (was excluded from numeric set). Winsorized (IQR) the viridis
  colour scale so offbeat-style outliers (max ~20 vs p95 ~1.6) don't crush the
  gradient.

## 2026-09-09 — crates: responsive plot, column checkboxes, more defaults
- UMAP plot now constrained to the left column width (was overflowing over the
  sidebar at first paint; `#plot` width:100% + `.plotly-graph-div` max-width:100%).
- Column visibility is now a checkbox panel (sidebar "Columns"): 14 defaults shown
  (added `attack_sharpness` back, `onset_rate` as "Rhythm"), 10 optional extras
  hidden unless ticked (`percussive_ratio`, `hf_ratio`, `low_mid_rumble`,
  `dynamic_range`, `swing`, `groove_stability`, `mid_harmonic_ratio`,
  `spectral_flatness/skewness/kurtosis`). Verified headless: toggling reveals/hides
  columns.
- Sidebar widened 210->260px so the player's progress bar isn't crushed.
