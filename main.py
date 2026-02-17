"""
EMG Lab Processing Pipeline
============================
Human Factors Lab - EMG Signal Processing

Processes Noraxon .mat EMG files through a standard pipeline:
  1. Load raw EMG from .mat file
  2. Discover all available channels/muscles automatically
  3. User selects one muscle to process
  4. Preprocess: Bandpass (20-450 Hz) → Notch (60 Hz) → Full-wave Rectification
  5. MVC normalization (max of available trials)
  6. Compute baseline RMS & Median Power Frequency (MPF)
  7. Compute endurance task RMS & MPF in 10-second windows
  8. Generate step-by-step visualizations
  9. Export results to CSV

Usage:
  python emg_lab_pipeline.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal as sig
from scipy.io import loadmat
from pathlib import Path
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================

EMG_FS = 2000              # Sampling frequency (Hz)
BANDPASS_FREQ = (20, 450)  # Bandpass filter range (Hz)
NOTCH_FREQ = 60            # Power line frequency (Hz) — 60 Hz for US, 50 Hz for EU
WINDOW_SEC = 10            # Endurance task analysis window (seconds)


# =============================================================================
# SIGNAL PROCESSING FUNCTIONS
# =============================================================================

def preprocess_emg(raw_signal, fs=EMG_FS):
    """
    Standard EMG preprocessing pipeline.

    Steps:
      1. Bandpass filter (20-450 Hz, 4th-order Butterworth, zero-phase)
         → removes motion artifacts (<20 Hz) and high-frequency noise (>450 Hz)
      2. Notch filter (60 Hz, Q=30, zero-phase)
         → removes power line interference
      3. Full-wave rectification (absolute value)
         → converts bipolar EMG to unipolar amplitude envelope

    Parameters:
        raw_signal : np.ndarray – 1D raw EMG signal
        fs : int – sampling frequency in Hz

    Returns:
        np.ndarray – preprocessed (rectified) EMG signal
    """
    # Step 1: Bandpass filter
    b, a = sig.butter(4, BANDPASS_FREQ, btype="bandpass", fs=fs)
    filtered = sig.filtfilt(b, a, raw_signal)

    # Step 2: Notch filter
    b_notch, a_notch = sig.iirnotch(NOTCH_FREQ, 30, fs=fs)
    notched = sig.filtfilt(b_notch, a_notch, filtered)

    # Step 3: Full-wave rectification
    rectified = np.abs(notched)

    return rectified


def compute_rms(signal_segment):
    """Compute Root Mean Square of a signal segment."""
    if len(signal_segment) == 0:
        return np.nan
    return np.sqrt(np.mean(signal_segment ** 2))


def compute_median_power_frequency(signal_segment, fs=EMG_FS):
    """
    Compute Median Power Frequency (MdPF) using Welch's method.

    MdPF is the frequency that divides the power spectrum into two equal halves.
    It is a robust indicator of muscle fatigue — MdPF decreases as the muscle
    fatigues due to a shift toward lower-frequency motor unit recruitment.

    Parameters:
        signal_segment : np.ndarray – EMG signal segment
        fs : int – sampling frequency

    Returns:
        float – median power frequency in Hz
    """
    if len(signal_segment) < 256:
        nperseg = len(signal_segment)
    else:
        nperseg = 256

    freqs, psd = sig.welch(signal_segment, fs=fs, nperseg=nperseg)
    cumulative_power = np.cumsum(psd)
    total_power = cumulative_power[-1]

    if total_power == 0:
        return np.nan

    median_freq = freqs[np.searchsorted(cumulative_power, total_power / 2)]
    return median_freq


def compute_mvc(emg_rectified, mvc_times, fs=EMG_FS):
    """
    Compute Maximum Voluntary Contraction from available MVC trials (1-3).

    For each trial, the peak value is computed as the mean of a ±250ms
    window around the maximum. The final MVC is the maximum across all
    provided trials.

    Parameters:
        emg_rectified : np.ndarray – preprocessed EMG signal
        mvc_times : list of tuples – [(start1, end1), ...] (1 to 3 trials)
        fs : int – sampling frequency

    Returns:
        float – MVC reference value
        list – individual trial peak values
    """
    trial_peaks = []
    window_samples = int(0.25 * fs)  # ±250 ms window

    for i, (t_start, t_end) in enumerate(mvc_times, 1):
        idx_start = int(t_start * fs)
        idx_end = int(t_end * fs)
        segment = emg_rectified[idx_start:idx_end]

        if len(segment) == 0:
            print(f"  ⚠ MVC trial {i}: empty segment ({t_start}-{t_end}s)")
            trial_peaks.append(np.nan)
            continue

        # Find max and average over ±250ms window around it
        max_idx = np.argmax(segment)
        win_start = max(0, max_idx - window_samples)
        win_end = min(len(segment), max_idx + window_samples + 1)
        peak_avg = np.mean(segment[win_start:win_end])

        trial_peaks.append(peak_avg)
        print(f"  MVC trial {i}: peak = {peak_avg:.2f} µV")

    mvc_value = np.nanmax(trial_peaks)
    n_valid = sum(1 for p in trial_peaks if not np.isnan(p))
    print(f"  ✓ MVC reference (max of {n_valid} trial(s)) = {mvc_value:.2f} µV")
    return mvc_value, trial_peaks


# =============================================================================
# EXTRACTION HELPERS
# =============================================================================

def extract_segment(emg_data, t_start, t_end, fs=EMG_FS):
    """Extract a time segment from EMG data given start/end in seconds."""
    idx_start = int(t_start * fs)
    idx_end = int(t_end * fs)
    return emg_data[idx_start:idx_end]


def time_axis(emg_data, fs=EMG_FS):
    """Generate time axis in seconds for a signal array."""
    return np.arange(len(emg_data)) / fs


# =============================================================================
# LOADING .MAT FILE
# =============================================================================

def load_noraxon_mat(mat_path):
    """
    Load a Noraxon .mat file and discover all available EMG channels.

    Parameters:
        mat_path : str or Path – path to .mat file

    Returns:
        dict – {signal_key: {"data": np.ndarray, "name": str, "frequency": float, "units": str}}
        dict – metadata (subject info, date, etc.)
    """
    print(f"\n📂 Loading: {mat_path}")
    data = loadmat(
        str(mat_path),
        simplify_cells=True,
        struct_as_record=False,
        squeeze_me=True,
    )

    # Find the record key (varies by filename)
    record_key = [k for k in data.keys() if not k.startswith("__")][0]
    record = data[record_key]

    # Extract metadata
    info = record["info"]
    metadata = {
        "subject": info.get("last_name", "Unknown"),
        "date": info.get("measurement_date", "Unknown"),
        "software": info.get("created_with_version", "Unknown"),
    }
    print(f"  Subject: {metadata['subject']}")
    print(f"  Date:    {metadata['date']}")

    # Discover all signals
    signals = record["movements"]["sources"]["signals"]
    channels = {}

    for sig_key in sorted(signals.keys()):
        ch_data = signals[sig_key]
        if ch_data.get("type") != "signal":
            continue

        muscle_name = ch_data["name"]
        n_samples = len(ch_data["data"])
        duration = n_samples / ch_data["frequency"]

        channels[sig_key] = {
            "data": ch_data["data"],
            "name": muscle_name,
            "frequency": ch_data["frequency"],
            "units": ch_data.get("units", "µV"),
        }
        print(f"  ✓ {sig_key}: {muscle_name}  ({n_samples} samples, {duration:.1f}s)")

    return channels, metadata


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def _safe_label(name):
    """Create a filesystem-safe label from a muscle name."""
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


def plot_raw_vs_processed(raw, processed, normalized, time_vec, muscle_name,
                          t_start, t_end, output_dir,
                          mvc_times=None, baseline_times=None, endurance_times=None):
    """Plot raw EMG → filtered → rectified → normalized for a time window,
    with event regions (MVCs, baseline, endurance) highlighted."""
    mask = (time_vec >= t_start) & (time_vec <= t_end)
    t = time_vec[mask]

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f"{muscle_name}: Processing Steps\n"
                 f"[{t_start:.1f}s – {t_end:.1f}s]", fontsize=13, fontweight="bold")

    # Raw
    axes[0].plot(t, raw[mask], color="steelblue", linewidth=0.4)
    axes[0].set_ylabel("Raw EMG (µV)")
    axes[0].set_title("Step 0: Raw Signal")
    axes[0].grid(True, alpha=0.3)

    # Bandpass + Notch (before rectification — recompute for illustration)
    b, a = sig.butter(4, BANDPASS_FREQ, btype="bandpass", fs=EMG_FS)
    bp = sig.filtfilt(b, a, raw)
    b_n, a_n = sig.iirnotch(NOTCH_FREQ, 30, EMG_FS)
    notched = sig.filtfilt(b_n, a_n, bp)

    axes[1].plot(t, notched[mask], color="darkorange", linewidth=0.4)
    axes[1].set_ylabel("Filtered (µV)")
    axes[1].set_title("Step 1-2: Bandpass (20-450 Hz) + Notch (60 Hz)")
    axes[1].grid(True, alpha=0.3)

    # Rectified
    axes[2].plot(t, processed[mask], color="green", linewidth=0.4)
    axes[2].set_ylabel("Rectified (µV)")
    axes[2].set_title("Step 3: Full-Wave Rectification")
    axes[2].grid(True, alpha=0.3)

    # Normalized
    axes[3].plot(t, normalized[mask], color="purple", linewidth=0.4)
    axes[3].set_ylabel("% MVC")
    axes[3].set_title("Step 4: MVC Normalization")
    axes[3].set_xlabel("Time (s)")
    axes[3].grid(True, alpha=0.3)

    # ── Highlight event regions on all subplots ──
    for ax in axes:
        # MVC trials (orange)
        if mvc_times:
            for i, (ms, me) in enumerate(mvc_times):
                label = "MVC Trials" if i == 0 else None
                ax.axvspan(ms, me, color="orange", alpha=0.15, label=label)

        # Baseline (green)
        if baseline_times:
            ax.axvspan(baseline_times[0], baseline_times[1],
                       color="green", alpha=0.15, label="Baseline")

        # Endurance task (red)
        if endurance_times:
            ax.axvspan(endurance_times[0], endurance_times[1],
                       color="red", alpha=0.10, label="Endurance Task")

    # Add a single shared legend from the last axis
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", fontsize=9,
                   framealpha=0.9, bbox_to_anchor=(0.99, 0.98))

    plt.tight_layout()
    fig.subplots_adjust(top=0.91)  # make room for suptitle + legend
    fname = output_dir / f"viz_preprocessing_{_safe_label(muscle_name)}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Saved: {fname.name}")


def plot_mvc_trials(raw_rectified, mvc_times, mvc_value, muscle_name, output_dir):
    """Plot the available MVC trials (1-3) with peak markers."""
    n_trials = len(mvc_times)
    fig, axes = plt.subplots(1, max(n_trials, 1), figsize=(5 * max(n_trials, 1), 4), sharey=True)
    if n_trials == 1:
        axes = [axes]  # Ensure axes is always a list
    fig.suptitle(f"{muscle_name}: MVC Trials\n"
                 f"MVC Reference = {mvc_value:.2f} µV ({n_trials} trial(s))",
                 fontsize=13, fontweight="bold")

    colors = ["#e74c3c", "#3498db", "#2ecc71"]
    for i, (t_start, t_end) in enumerate(mvc_times):
        segment = extract_segment(raw_rectified, t_start, t_end)
        t = np.arange(len(segment)) / EMG_FS + t_start

        axes[i].plot(t, segment, color=colors[i % len(colors)], linewidth=0.5)
        axes[i].axhline(y=mvc_value, color="black", linestyle="--", alpha=0.6, label="MVC ref")
        axes[i].set_title(f"MVC Trial {i + 1}")
        axes[i].set_xlabel("Time (s)")
        axes[i].grid(True, alpha=0.3)
        if i == 0:
            axes[i].set_ylabel("Rectified EMG (µV)")
        axes[i].legend(fontsize=8)

    plt.tight_layout()
    fname = output_dir / f"viz_mvc_trials_{_safe_label(muscle_name)}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Saved: {fname.name}")



def plot_psd_comparison(raw_segment, processed_segment, muscle_name, output_dir):
    """Plot power spectral density before and after filtering."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle(f"{muscle_name}: Power Spectral Density",
                 fontsize=13, fontweight="bold")

    nperseg = min(2048, len(raw_segment))
    f_raw, psd_raw = sig.welch(raw_segment, fs=EMG_FS, nperseg=nperseg)
    f_proc, psd_proc = sig.welch(processed_segment, fs=EMG_FS, nperseg=nperseg)

    axes[0].semilogy(f_raw, psd_raw, color="steelblue")
    axes[0].set_title("Before Filtering (Raw)")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD (µV²/Hz)")
    axes[0].axvline(60, color="red", linestyle="--", alpha=0.5, label="60 Hz")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(0, 500)

    axes[1].semilogy(f_proc, psd_proc, color="green")
    axes[1].set_title("After Filtering (Processed)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("PSD (µV²/Hz)")
    axes[1].axvline(60, color="red", linestyle="--", alpha=0.5, label="60 Hz")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(0, 500)

    plt.tight_layout()
    fname = output_dir / f"viz_psd_{_safe_label(muscle_name)}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Saved: {fname.name}")


# =============================================================================
# USER INPUT
# =============================================================================

def get_user_inputs():
    """Collect all required inputs from the student."""

    print("\n" + "=" * 65)
    print("  EMG LAB PROCESSING PIPELINE")
    print("  Human Factors Lab")
    print("=" * 65)

    # ── File path ──
    mat_path = input("\n📁 Path to .mat file: ").strip().strip('"').strip("'")

    # ── Load file and discover channels ──
    channels, metadata = load_noraxon_mat(mat_path)

    if not channels:
        print("❌ No EMG channels found in file. Exiting.")
        exit(1)

    # ── Present available muscles and let user choose ──
    print("\n── Available Muscles ──")
    sig_keys = sorted(channels.keys())
    for i, key in enumerate(sig_keys, 1):
        print(f"  [{i}] {channels[key]['name']}")

    while True:
        choice = input(f"\n💪 Select muscle to process (1-{len(sig_keys)}): ").strip()
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(sig_keys):
                selected_key = sig_keys[idx]
                break
            else:
                print(f"  ⚠ Enter a number between 1 and {len(sig_keys)}")
        except ValueError:
            print(f"  ⚠ Enter a number between 1 and {len(sig_keys)}")

    selected = channels[selected_key]
    print(f"  ✓ Selected: {selected['name']}")

    # ── MVC trials ──
    print("\n── MVC Trial Timestamps (seconds from recording start) ──")
    print("  (Leave both start and end blank to skip a trial)")
    mvc_times = []
    for i in range(1, 4):
        start_str = input(f"  MVC{i} start (s): ").strip()
        end_str = input(f"  MVC{i} end   (s): ").strip()
        if start_str == "" and end_str == "":
            print(f"  ⏭ MVC trial {i} skipped")
            continue
        if start_str == "" or end_str == "":
            print(f"  ⚠ MVC trial {i}: both start and end are required — skipping")
            continue
        try:
            mvc_times.append((float(start_str), float(end_str)))
        except ValueError:
            print(f"  ⚠ MVC trial {i}: invalid number — skipping")
            continue

    if not mvc_times:
        print("  ❌ At least one MVC trial is required. Exiting.")
        exit(1)
    print(f"  ✓ {len(mvc_times)} MVC trial(s) provided")

    # ── Baseline ──
    print("\n── Rest Baseline ──")
    baseline_start = float(input("  Baseline start (s): "))
    baseline_end = float(input("  Baseline end   (s): "))

    # ── Endurance task ──
    print("\n── Endurance Task ──")
    endurance_start = float(input("  Endurance task start (s): "))
    endurance_end = float(input("  Endurance task end   (s): "))

    # ── Visualization window ──
    # Default: span all events (earliest start to latest end) with 5s padding
    all_event_times = [baseline_start, baseline_end, endurance_start, endurance_end]
    for (ms, me) in mvc_times:
        all_event_times.extend([ms, me])
    default_viz_start = max(0, min(all_event_times) - 5.0)
    default_viz_end = max(all_event_times) + 5.0

    print("\n── Visualization Time Window ──")
    print(f"  (Default covers all events: {default_viz_start:.1f}s – {default_viz_end:.1f}s)")
    print("  Leave blank to use default.")
    viz_start_str = input(f"  Viz start (s) [default: {default_viz_start:.1f}]: ").strip()
    viz_end_str = input(f"  Viz end   (s) [default: {default_viz_end:.1f}]: ").strip()
    viz_start = float(viz_start_str) if viz_start_str else default_viz_start
    viz_end = float(viz_end_str) if viz_end_str else default_viz_end

    return {
        "mat_path": mat_path,
        "selected_key": selected_key,
        "channels": channels,
        "metadata": metadata,
        "mvc_times": mvc_times,
        "baseline": (baseline_start, baseline_end),
        "endurance": (endurance_start, endurance_end),
        "viz_window": (viz_start, viz_end),
    }


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def run_pipeline(params):
    """
    Execute the full EMG processing pipeline for the selected muscle.

    Parameters:
        params : dict – output from get_user_inputs()
    """

    mat_path = Path(params["mat_path"])
    channels = params["channels"]
    metadata = params["metadata"]
    selected_key = params["selected_key"]
    mvc_times = params["mvc_times"]
    baseline = params["baseline"]
    endurance = params["endurance"]
    viz_window = params["viz_window"]

    ch = channels[selected_key]
    muscle_name = ch["name"]
    raw = ch["data"]
    fs = int(ch["frequency"])
    t_vec = time_axis(raw, fs)

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = _safe_label(muscle_name)
    output_dir = mat_path.parent / f"emg_results_{safe_name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n📁 Output directory: {output_dir}")

    # ── STEP 1: Preprocess ──
    print(f"\n{'─'*55}")
    print(f"  Processing: {muscle_name}")
    print(f"{'─'*55}")

    print("  ▸ Preprocessing (bandpass → notch → rectify)...")
    processed = preprocess_emg(raw, fs)

    # ── PSD comparison ──
    seg_raw = extract_segment(raw, viz_window[0], viz_window[1], fs)
    seg_proc = extract_segment(processed, viz_window[0], viz_window[1], fs)
    if len(seg_raw) > 0:
        plot_psd_comparison(seg_raw, seg_proc, muscle_name, output_dir)

    # ── STEP 2: MVC ──
    print(f"  ▸ Computing MVC from {len(mvc_times)} trial(s)...")
    mvc_value, trial_peaks = compute_mvc(processed, mvc_times, fs)
    plot_mvc_trials(processed, mvc_times, mvc_value, muscle_name, output_dir)

    # ── STEP 3: Normalize to %MVC ──
    if mvc_value > 0 and not np.isnan(mvc_value):
        normalized = (processed / mvc_value) * 100.0
    else:
        print("  ⚠ MVC is zero/NaN. Skipping normalization — using raw rectified values.")
        normalized = processed

    # ── Visualize all processing steps (raw → filtered → rectified → normalized) ──
    plot_raw_vs_processed(raw, processed, normalized, t_vec, muscle_name,
                          viz_window[0], viz_window[1], output_dir,
                          mvc_times=mvc_times, baseline_times=baseline,
                          endurance_times=endurance)

    # ── STEP 4: Baseline metrics ──
    print("  ▸ Computing baseline metrics...")
    baseline_seg_norm = extract_segment(normalized, baseline[0], baseline[1], fs)
    baseline_seg_raw = extract_segment(processed, baseline[0], baseline[1], fs)

    baseline_rms = compute_rms(baseline_seg_norm)
    baseline_mpf = compute_median_power_frequency(baseline_seg_raw, fs)
    print(f"    Baseline RMS = {baseline_rms:.2f} %MVC,  MPF = {baseline_mpf:.1f} Hz")

    baseline_row = {
        "subject": metadata["subject"],
        "recording_date": metadata["date"],
        "muscle": muscle_name,
        "phase": "baseline",
        "window_num": 0,
        "window_start_s": baseline[0],
        "window_end_s": baseline[1],
        "RMS_%MVC": round(baseline_rms, 4),
        "MPF_Hz": round(baseline_mpf, 2),
        "MVC_uV": round(mvc_value, 4),
    }

    # ── STEP 5: Endurance task — 10-second windows ──
    print(f"  ▸ Computing endurance metrics ({WINDOW_SEC}s windows)...")
    endurance_rows = []
    t_start = endurance[0]
    t_end = endurance[1]
    window_num = 0

    while t_start + WINDOW_SEC <= t_end:
        w_end = t_start + WINDOW_SEC
        win_norm = extract_segment(normalized, t_start, w_end, fs)
        win_raw = extract_segment(processed, t_start, w_end, fs)

        w_rms = compute_rms(win_norm)
        w_mpf = compute_median_power_frequency(win_raw, fs)

        endurance_rows.append({
            "subject": metadata["subject"],
            "recording_date": metadata["date"],
            "muscle": muscle_name,
            "phase": "endurance",
            "window_num": window_num,
            "window_start_s": t_start,
            "window_end_s": w_end,
            "RMS_%MVC": round(w_rms, 4),
            "MPF_Hz": round(w_mpf, 2),
            "MVC_uV": round(mvc_value, 4),
        })

        t_start += WINDOW_SEC
        window_num += 1

    # Handle remaining partial window if ≥ 2 seconds of data
    if t_start < t_end and (t_end - t_start) >= 2.0:
        win_norm = extract_segment(normalized, t_start, t_end, fs)
        win_raw = extract_segment(processed, t_start, t_end, fs)

        w_rms = compute_rms(win_norm)
        w_mpf = compute_median_power_frequency(win_raw, fs)

        endurance_rows.append({
            "subject": metadata["subject"],
            "recording_date": metadata["date"],
            "muscle": muscle_name,
            "phase": "endurance",
            "window_num": window_num,
            "window_start_s": t_start,
            "window_end_s": t_end,
            "RMS_%MVC": round(w_rms, 4),
            "MPF_Hz": round(w_mpf, 2),
            "MVC_uV": round(mvc_value, 4),
        })
        window_num += 1

    print(f"    → {window_num} windows computed")

    # ── Endurance metric plots ──
    endurance_df = pd.DataFrame(endurance_rows)

    # ── STEP 6: Export to CSV ──
    print(f"\n{'='*55}")
    print("  EXPORTING RESULTS")
    print(f"{'='*55}")

    # Combine baseline + endurance
    all_rows = [baseline_row] + endurance_rows
    results_df = pd.DataFrame(all_rows)

    # ── Add datetime columns ──
    # Parse the recording start datetime from metadata (Noraxon ISO format)
    try:
        rec_start = pd.to_datetime(metadata["date"])
    except Exception:
        rec_start = None

    if rec_start is not None:
        # Absolute datetime at each window start
        results_df["datetime"] = results_df["window_start_s"].apply(
            lambda s: rec_start + pd.Timedelta(seconds=s)
        )
        results_df["date"] = results_df["datetime"].dt.strftime("%Y-%m-%d")
        results_df["time"] = results_df["datetime"].dt.strftime("%H:%M:%S")
        # Seconds elapsed since recording started
        results_df["elapsed_s"] = results_df["window_start_s"]

        # Reorder columns: put time info up front
        time_cols = ["subject", "recording_date", "date", "time", "elapsed_s", "datetime"]
        other_cols = [c for c in results_df.columns if c not in time_cols]
        results_df = results_df[time_cols + other_cols]
    else:
        # Fallback if date couldn't be parsed
        results_df["elapsed_s"] = results_df["window_start_s"]

    csv_path = output_dir / "emg_metrics.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"  ✓ Metrics CSV: {csv_path.name}")

    # ── Summary ──
    n_viz = len(list(output_dir.glob("viz_*.png")))
    print(f"\n{'='*55}")
    print("  PROCESSING COMPLETE ✓")
    print(f"{'='*55}")
    print(f"  Muscle:            {muscle_name}")
    print(f"  MVC reference:     {mvc_value:.2f} µV")
    print(f"  MVC trials used:   {len(mvc_times)}")
    print(f"  Baseline RMS:      {baseline_rms:.2f} %MVC")
    print(f"  Baseline MPF:      {baseline_mpf:.1f} Hz")
    print(f"  Endurance windows: {window_num}")
    print(f"  Visualizations:    {n_viz}")
    print(f"  Output directory:  {output_dir}")
    print()

    # Print results table
    print("  ── Results ──")
    print(results_df.to_string(index=False))

    return results_df


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    params = get_user_inputs()
    results = run_pipeline(params)