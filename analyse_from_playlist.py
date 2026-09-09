#!/usr/bin/env python3
"""
DJ Playlist Analysis - Parallel Processing Version
===================================================
Uses ProcessPoolExecutor for parallel track analysis on multi-core CPUs

Performance notes:
- BLAS/OpenMP threads are pinned to 1 PER WORKER so N workers really use N cores
  (otherwise each worker spawns its own thread pool and they thrash).
- Heavy spectral math runs at SPECTRAL_SR (22.05 kHz) in 30 s chunks, so peak
  RAM per worker stays small (no full-track STFT matrices) and we can afford
  more workers without swapping.
- Results are checkpointed to a partial CSV every CHECKPOINT_EVERY tracks; if
  the run crashes, the next run picks up where it left off (resume logic keys
  on Title+Artist, and the partial file is merged + removed on normal save).

Environment:
- MH_WORKERS  number of parallel workers (default min(6, cpu_count))
"""

import os

# Pin per-worker thread pools BEFORE numpy/essentia are imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import csv
import multiprocessing
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import essentia.standard as es
import librosa
from scipy.ndimage import median_filter


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

SAMPLE_RATE = 44100        # for Essentia key/BPM detection
SPECTRAL_SR = 22050        # for librosa spectral features (half RAM, content below 11 kHz preserved)
CHUNK_SEC = 30             # spectral features computed in chunks (running statistics, low RAM)
NUM_WORKERS = int(os.environ.get("MH_WORKERS", 0)) or min(6, multiprocessing.cpu_count())
CHECKPOINT_EVERY = 25      # flush analyzed results to partial CSV every N tracks


# -------------------------------------------------------------------
# DSP Feature Extraction
# -------------------------------------------------------------------

def spectral_features(y, sr, beat_times=None):
    """Compute DSP features: energy, spectral, groove, timbre, structure.

    Memory-friendly implementation: STFT-sized work happens in CHUNK_SEC blocks
    with running statistics, so peak RAM stays flat regardless of track length.
    All STFT-derived quantities (HPSS included) come from ONE complex STFT per
    chunk; per-frame band energies are kept as compact 1-D arrays.

    Args:
        y: mono float32 signal at `sr`
        sr: sample rate (SPECTRAL_SR)
        beat_times: beat positions in seconds (from RhythmExtractor2013) or None
    """

    n_fft = 2048
    hop = 512
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    hop_sec = hop / sr

    # Frequency band masks
    hf_mask = freqs >= 6000
    bass_mask = freqs < 200
    sub_mask = freqs < 60
    low_mask = freqs < 150                 # kick band
    low_mid_mask = (freqs >= 100) & (freqs < 200)   # rumble band
    mid_mask = (freqs >= 300) & (freqs < 3000)      # vocal/offbeat band

    # Per-frame 1-D features (kept whole-track, cheap)
    rms_frames, centroid_frames = [], []
    low_frames, mid_frames = [], []

    # Whole-track spectral energy accumulators
    total_energy = hf_energy = bass_energy = sub_energy = 0.0
    harm_energy_all = 0.0                  # harmonic STFT energy (all bands)
    rumble_num = rumble_den = 0.0          # sustained (non-percussive) low-mid share
    mid_harm_energy = mid_total_energy = 0.0
    flat_num = 0.0
    # Spectral shape moments (weighted across frames)
    m2 = m3 = m4 = w_sum = 0.0

    # Onset envelope (mel-based internally -> small) once for the whole track
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    flux_mean = float(np.mean(onset_env))
    flux_std = float(np.std(onset_env))

    # STFT / HPSS in chunks
    chunk_len = CHUNK_SEC * sr
    for start in range(0, len(y), chunk_len):
        chunk = y[start:start + chunk_len]
        if len(chunk) < n_fft:
            continue

        S = np.abs(librosa.stft(chunk, n_fft=n_fft, hop_length=hop))
        # Harmonic/percussive soft mask on the magnitude (same method librosa
        # uses internally) -> one STFT serves both harmonic and percussive stats.
        harm = median_filter(S, size=(3, 17))
        perc = median_filter(S, size=(17, 3))
        harm_mask = librosa.util.softmask(harm, perc, power=2)
        harm_e = (harm_mask * S) ** 2
        del harm, perc, harm_mask
        S_e = S ** 2
        Sh_p = harm_e

        rms_frames.append(librosa.feature.rms(S=S)[0])
        centroid_frames.append(librosa.feature.spectral_centroid(S=S, sr=sr)[0])
        low_frames.append(S_e[low_mask].sum(axis=0))
        mid_frames.append(S_e[mid_mask].sum(axis=0))

        total_energy += float(S_e.sum())
        hf_energy += float(S_e[hf_mask].sum())
        bass_energy += float(S_e[bass_mask].sum())
        sub_energy += float(S_e[sub_mask].sum())

        # Rumble: sustained share of low-mid band
        band_e = S_e[low_mid_mask].sum()
        rumble_den += float(band_e)
        rumble_num += float(Sh_p[low_mid_mask].sum())

        # Vocal proxy: harmonic share of the mid (vocal) band
        mid_harm_energy += float(Sh_p[mid_mask].sum())
        mid_total_energy += float(S_e[mid_mask].sum())

        # Whole-track harmonic/total energy for percussive ratio
        harm_energy_all += float(Sh_p.sum())

        flat_num += float(np.sum(librosa.feature.spectral_flatness(S=S)[0]))

        # Spectral shape moments over LOG frequency (perceptually scaled,
        # keeps skew/kurtosis in a stable range across tracks)
        p = S_e / (S_e.sum(axis=0, keepdims=True) + 1e-9)   # energy dist per frame
        f = np.log2(freqs + 1.0)[:, None]
        mu = (p * f).sum(axis=0)                            # per-frame mean freq
        d = f - mu
        m2 += float(np.mean((p * d**2).sum(axis=0)))
        m3 += float(np.mean((p * d**3).sum(axis=0)))
        m4 += float(np.mean((p * d**4).sum(axis=0)))
        w_sum += p.shape[1]

        del S, Sh_p, S_e, p, d

    rms = np.concatenate(rms_frames)
    centroid = np.concatenate(centroid_frames)
    low = np.concatenate(low_frames)
    mid = np.concatenate(mid_frames)

    # --- basic spectral (v1 columns, same meaning) ---
    rms_mean, rms_std = float(np.mean(rms)), float(np.std(rms))
    centroid_mean, centroid_std = float(np.mean(centroid)), float(np.std(centroid))
    # Percussive share in STFT domain (v1 used waveform domain, comparable range)
    percussive_ratio = float(1.0 - harm_energy_all / (total_energy + 1e-9))

    hf_ratio = float(hf_energy / (total_energy + 1e-9))
    bass_ratio = float(bass_energy / (total_energy + 1e-9))
    sub_bass_ratio = float(sub_energy / (total_energy + 1e-9))
    low_mid_rumble = float(rumble_num / (rumble_den + 1e-9))
    mid_harmonic_ratio = float(mid_harm_energy / (mid_total_energy + 1e-9))
    spectral_flatness = float(flat_num / max(1, len(centroid)))

    # Spectral skewness / kurtosis (frequency-domain shape, moments are mean-centred)
    var = m2 / (w_sum + 1e-9)
    skew = float((m3 / (w_sum + 1e-9)) / (var**1.5 + 1e-12))
    kurt = float((m4 / (w_sum + 1e-9)) / (var**2 + 1e-12))

    # --- onsets / groove ---
    onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=hop)
    onset_times = onset_frames * hop_sec
    duration_sec = len(y) / sr
    onset_rate = float(len(onset_frames) / (duration_sec + 1e-9))

    attack_sharpness = float(np.max(np.diff(onset_env))) if len(onset_env) > 1 else 0.0

    # Inter-onset variability (syncopation proxy): std/mean of inter-onset intervals
    if len(onset_times) > 3:
        ioi = np.diff(onset_times)
        ioi = ioi[ioi < 2.0]  # ignore long gaps
        syncopation = float(np.std(ioi) / (np.mean(ioi) + 1e-9)) if len(ioi) > 2 else 0.0
    else:
        syncopation = 0.0

    # Beat-based features
    if beat_times is not None and len(beat_times) > 4:
        bt = np.asarray(beat_times, dtype=float)
        beat_iv = np.diff(bt)
        groove_stability = float(np.std(beat_iv) / (np.mean(beat_iv) + 1e-9))

        beat_frames = np.clip((bt / hop_sec).astype(int), 0, len(low) - 1)

        def _at(arr, frames, half):
            idx = frames - half
            idx = idx[(idx >= 0) & (idx < len(arr))]
            return arr[idx]

        # four_on_floor: low-band energy ON the beat vs BETWEEN beats
        n_half = max(1, int(0.05 / hop_sec))
        on_beat = _at(low, beat_frames, n_half).mean() if len(beat_frames) else 0.0
        grid = np.arange(len(low))
        beat_mask = np.zeros(len(low), dtype=bool)
        beat_mask[beat_frames] = True
        between = low[~beat_mask].mean() if (~beat_mask).any() else 1e-9
        four_on_floor = float(on_beat / (between + 1e-9))

        # offbeat_index: mid-band energy at half-beat points vs on beats
        half_pts = ((bt[:-1] + bt[1:]) / 2)
        half_frames = np.clip((half_pts / hop_sec).astype(int), 0, len(mid) - 1)
        off_on = mid[half_frames].mean() if len(half_frames) else 0.0
        on_mid = mid[beat_frames].mean() if len(beat_frames) else 1e-9
        offbeat_index = float(off_on / (on_mid + 1e-9))

        # swing: kick transients (peaks of low-band energy) offset from the beat
        # grid. Measured on the KICK band (not all onsets) and relative to the
        # *detected* beat positions, so grid offset/orchestral push-pull is
        # visible while unrelated percussion does not wash it out.
        beat_period = float(np.median(np.diff(bt)))
        kick_thresh = np.percentile(low, 90)
        kick_idx = np.where(low > kick_thresh)[0]
        if len(kick_idx) > 8:
            # collapse consecutive above-threshold frames into one transient
            gaps = np.where(np.diff(kick_idx) > 4)[0]
            starts = np.r_[kick_idx[0], kick_idx[gaps + 1]]
            kick_times = starts * hop_sec
            # distance of each kick to nearest detected beat, as fraction of period
            d_beat = np.abs(kick_times[:, None] - bt[None, :])
            d_min = d_beat.min(axis=1)
            swing = float(np.mean(d_min) / (beat_period / 2))  # 0=locked .. 1=midway
        else:
            swing = 0.0
    else:
        groove_stability = four_on_floor = offbeat_index = swing = 0.0

    # --- structure ---
    # dynamic_range: robust spread of short-window RMS (p95 vs p10)
    dynamic_range = float(np.percentile(rms, 95) / (np.percentile(rms, 10) + 1e-9))

    return {
        # v1 columns
        "rms_mean": rms_mean,
        "rms_std": rms_std,
        "centroid_mean": centroid_mean,
        "centroid_std": centroid_std,
        "flux_mean": flux_mean,
        "flux_std": flux_std,
        "percussive_ratio": round(percussive_ratio, 4),
        "onset_rate": onset_rate,
        "hf_ratio": hf_ratio,
        "bass_ratio": bass_ratio,
        "attack_sharpness": attack_sharpness,
        # v2: groove
        "four_on_floor": round(four_on_floor, 4),
        "offbeat_index": round(offbeat_index, 4),
        "sub_bass_ratio": round(sub_bass_ratio, 4),
        "low_mid_rumble": round(low_mid_rumble, 4),
        "syncopation": round(syncopation, 4),
        "swing": round(swing, 4),
        "groove_stability": round(groove_stability, 4),
        # v2: timbre
        "spectral_skewness": round(skew, 4),
        "spectral_kurtosis": round(kurt, 4),
        "spectral_flatness": round(spectral_flatness, 4),
        "mid_harmonic_ratio": round(mid_harmonic_ratio, 4),  # vocal-band tonalness proxy
        # v2: structure
        "dynamic_range": round(dynamic_range, 3),
    }


# -------------------------------------------------------------------
# Track Analysis
# -------------------------------------------------------------------

def analyze_track(file_path: str, track_number: int, title: str, artist: str, album: str):
    """
    Analyze a single track and return results with playlist metadata.

    Args:
        file_path: Path to audio file (from CSV)
        track_number: Track position in playlist
        title: Track title
        artist: Artist name
        album: Album name

    Returns:
        Dictionary with playlist metadata + MIR features, or None on error
    """
    # Handle special paths (history cache, etc)
    if "#history#" in file_path or not Path(file_path).exists():
        return {"error": "skip", "track_num": track_number, "title": title}

    try:
        # Essentia loader → resample + mono
        audio = es.MonoLoader(filename=str(file_path), sampleRate=SAMPLE_RATE)()

        # Key detection
        key_extractor = es.KeyExtractor()
        key, mode, key_strength = key_extractor(audio)

        # BPM detection with retry on buffer error
        max_retries = 3
        for attempt in range(max_retries):
            try:
                rhythm = es.RhythmExtractor2013(method="multifeature")
                bpm, beats, bpm_conf, _, _ = rhythm(audio)
                break
            except RuntimeError as e:
                if "buffer is full" in str(e) and attempt < max_retries - 1:
                    continue  # Retry
                raise

        # Librosa features at reduced rate (half RAM; all analyzed bands < 11 kHz)
        y = librosa.resample(np.asarray(audio, dtype=np.float32),
                             orig_sr=SAMPLE_RATE, target_sr=SPECTRAL_SR)
        del audio
        feats = spectral_features(y, SPECTRAL_SR, beat_times=beats)
        del y

        return {
            "#": track_number,
            "Title": title,
            "Artist": artist,
            "Album": album,
            "key": key,
            "mode": mode,
            "key_strength": round(float(key_strength), 3),
            "bpm": round(float(bpm), 2),
            "bpm_confidence": round(float(bpm_conf), 3),
            **feats
        }

    except Exception as e:
        return {"error": str(e), "track_num": track_number, "title": title}


# -------------------------------------------------------------------
# Helper Functions for Incremental Analysis
# -------------------------------------------------------------------

def find_existing_analysis(csv_path: str | Path) -> Path | None:
    """Find existing analysis file for a given playlist CSV."""
    analysed_dir = Path("analysed_playlists")
    if not analysed_dir.exists():
        return None

    # Extract stem from path or string
    csv_name = Path(csv_path).stem
    pattern = f"analysis_{csv_name}_tracks_*.csv"
    existing = list(analysed_dir.glob(pattern))

    if existing:
        # Return the most recently modified one
        return max(existing, key=lambda p: p.stat().st_mtime)
    return None


def load_existing_analysis(path: Path | None) -> pd.DataFrame | None:
    """Load existing analysis data if file exists."""
    if path is None:
        return None
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception:
        pass
    return None


def get_analyzed_tracks(existing_df: pd.DataFrame) -> set[tuple]:
    """Get set of (title, artist) tuples from existing analysis."""
    tracks = set()
    for _, row in existing_df.iterrows():
        title = str(row.get('Title', '')).strip().lower()
        artist = str(row.get('Artist', '')).strip().lower()
        if title and artist:
            tracks.add((title, artist))
    return tracks


def merge_and_save_results(csv_path: str | Path, existing_df: pd.DataFrame, new_results: list[dict], start: int, end: int):
    """Merge existing and new results, save to file."""
    new_df = pd.DataFrame(new_results)
    csv_stem = Path(csv_path).stem

    if existing_df is not None and not existing_df.empty:
        # Combine and remove duplicates (keep first occurrence)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=['Title', 'Artist'], keep='first')

        # Sort by track number
        combined['#'] = pd.to_numeric(combined['#'], errors='coerce').fillna(0).astype(int)
        combined = combined.sort_values('#').reset_index(drop=True)

        max_track = combined['#'].max()
        output_name = f"analysis_{csv_stem}_tracks_1-{max_track}.csv"
    else:
        combined = new_df
        output_name = f"analysis_{csv_stem}_tracks_{start}-{end}.csv"

    Path("analysed_playlists").mkdir(parents=True, exist_ok=True)
    output_path = Path("analysed_playlists") / output_name

    # Remove old individual files if merging
    if existing_df is not None and not existing_df.empty:
        old_files = list(Path("analysed_playlists").glob(f"analysis_{csv_stem}_tracks_*.csv"))
        for old_file in old_files:
            if old_file != output_path:
                old_file.unlink()

    combined.to_csv(output_path, index=False)
    return output_path, len(combined)


def save_checkpoint(results: list[dict], path: Path):
    """Rewrite partial CSV from current results (crash-recovery checkpoint)."""
    good = [r for r in results if not r.get('error')]
    if good:
        pd.DataFrame(good).to_csv(path, index=False)


def load_partial_results(csv_stem: str) -> pd.DataFrame | None:
    """Load checkpointed partial results for a playlist (resume after crash)."""
    partials = list(Path("analysed_playlists").glob(f"partial_{csv_stem}_tracks_*.csv"))
    frames = []
    for pf in partials:
        try:
            df = pd.read_csv(pf)
            if not df.empty:
                frames.append(df)
                print(f"  ✓ Resuming {len(df)} checkpointed track(s) from {pf.name}")
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else None


# -------------------------------------------------------------------
# Main Execution
# -------------------------------------------------------------------

def main():
    print("=" * 70)
    print("DJ PLAYLIST ANALYSIS")
    print("=" * 70)

    # 1. Select CSV file
    print("\nAvailable CSV files:")
    csv_files = list(Path("playlists_to_analyse").glob("*.csv"))

    if not csv_files:
        print("[ERROR] No CSV files found in playlists_to_analyse directory.")
        return

    for idx, csv_file in enumerate(csv_files, 1):
        print(f"  {idx}. {csv_file.name}")

    while True:
        try:
            csv_choice = int(input(f"\nSelect CSV file (1-{len(csv_files)}): "))
            if 1 <= csv_choice <= len(csv_files):
                selected_csv = csv_files[csv_choice - 1]
                break
            print(f"Please enter a number between 1 and {len(csv_files)}")
        except ValueError:
            print("Invalid input. Please enter a number.")

    print(f"\n✓ Selected: {selected_csv.name}")

    # 2. Check for existing analysis
    existing_analysis_path = find_existing_analysis(selected_csv.name)
    existing_df = load_existing_analysis(existing_analysis_path) if existing_analysis_path else None

    if existing_df is not None and not existing_df.empty:
        print(f"\n✓ Found existing analysis: {existing_analysis_path.name}")
        print(f"  Tracks already analyzed: {len(existing_df)}")
    else:
        existing_df = None
        print("\n[INFO] No existing analysis found - will analyze from scratch.")

    # Fold in checkpointed partial results from a previous crashed/aborted run
    partial_df = load_partial_results(Path(selected_csv.name).stem)
    if partial_df is not None:
        existing_df = partial_df if existing_df is None else \
            pd.concat([existing_df, partial_df], ignore_index=True)

    # 3. Read CSV and count tracks
    with open(selected_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        all_tracks = list(reader)

    total_tracks = len(all_tracks)
    print(f"✓ Found {total_tracks} tracks in source playlist")

    # 4. Get already analyzed tracks
    analyzed_tracks = get_analyzed_tracks(existing_df) if existing_df is not None else set()

    # 5. Select track range
    print(f"\n{'─' * 70}")
    print("SELECT TRACK RANGE")
    print(f"{'─' * 70}")

    while True:
        try:
            start = int(input(f"Start track # (1-{total_tracks}): "))
            if 1 <= start <= total_tracks:
                break
            print(f"Please enter a number between 1 and {total_tracks}")
        except ValueError:
            print("Invalid input. Please enter a number.")
        except KeyboardInterrupt:
            print("\n\nAnalysis cancelled.")
            return

    while True:
        try:
            end = int(input(f"End track # ({start}-{total_tracks}): "))
            if start <= end <= total_tracks:
                break
            print(f"Please enter a number between {start} and {total_tracks}")
        except ValueError:
            print("Invalid input. Please enter a number.")
        except KeyboardInterrupt:
            print("\n\nAnalysis cancelled.")
            return

    # 6. Filter selected tracks and identify new ones
    selected_tracks = [t for t in all_tracks if start <= int(t['#']) <= end]

    new_tracks = []
    skipped_count = 0
    for t in selected_tracks:
        title = t.get('Title', '').strip().lower()
        artist = t.get('Artist', '').strip().lower()
        if title and artist and (title, artist) in analyzed_tracks:
            skipped_count += 1
        else:
            new_tracks.append(t)

    if skipped_count > 0:
        print(f"\n✓ Skipping {skipped_count} already-analyzed tracks")

    print(f"✓ Analyzing {len(new_tracks)} new tracks from #{start} to #{end}")
    print(f"{'─' * 70}\n")

    # 7. Analyze only new tracks (parallel)
    print(f"✓ Using {NUM_WORKERS} parallel workers\n")

    results = []
    task_args = [
        (track_data['File name'], int(track_data['#']), track_data['Title'],
         track_data['Artist'], track_data['Album'])
        for track_data in new_tracks
    ]

    # Crash-recovery checkpoint file for this range
    Path("analysed_playlists").mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path("analysed_playlists") / f"partial_{Path(selected_csv.name).stem}_tracks_{start}-{end}.csv"

    since_checkpoint = 0
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        future_to_track = {executor.submit(analyze_track, *args): args[1] for args in task_args}

        try:
            for future in as_completed(future_to_track):
                track_num = future_to_track[future]
                try:
                    result = future.result()
                    if result and result.get('error') != 'skip':
                        results.append(result)
                        if not result.get('error'):
                            since_checkpoint += 1
                            if since_checkpoint >= CHECKPOINT_EVERY:
                                save_checkpoint(results, checkpoint_path)
                                since_checkpoint = 0
                        progress = len(results) / len(task_args) * 100
                        print(f"[{track_num}/{end}] {progress:.0f}% complete")
                except Exception as e:
                    print(f"[ERROR] Track #{track_num}: {e}")
        except KeyboardInterrupt:
            save_checkpoint(results, checkpoint_path)
            print(f"\n[!] Interrupted - {len(results)} result(s) checkpointed to {checkpoint_path.name}.")
            print("    Re-run with the same range to resume from the checkpoint.")
            return

    # Final flush of anything not yet checkpointed
    save_checkpoint(results, checkpoint_path)

    # Filter out error entries
    results = [r for r in results if not r.get('error', '').startswith('In RhythmExtractor')]

    # 8. Save and merge results
    if results:
        output_path, total_count = merge_and_save_results(
            selected_csv.name, existing_df, results, start, end
        )
        # Merge succeeded - checkpoint no longer needed
        if checkpoint_path.exists():
            checkpoint_path.unlink()

        print(f"\n{'=' * 70}")
        print(f"✓ Analysis complete!")
        print(f"✓ New tracks analyzed: {len(results)}")
        print(f"✓ Total tracks in merged file: {total_count}")
        print(f"✓ Results saved to: {output_path}")
        print(f"{'=' * 70}")
    elif existing_df is not None and not existing_df.empty:
        print(f"\n{'=' * 70}")
        print(f"✓ All tracks in selected range were already analyzed.")
        print(f"✓ Existing analysis: {existing_analysis_path.name} ({len(existing_df)} tracks)")
        print(f"{'=' * 70}")
    else:
        print("\n[WARN] No tracks were successfully analyzed.")


if __name__ == "__main__":
    main()
