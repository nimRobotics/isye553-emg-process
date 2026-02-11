# EMG Lab Processing Pipeline

Human Factors Lab — EMG Signal Processing

---

## Overview

This script processes surface EMG data exported from **Noraxon MR3** as `.mat` files. It walks you through a standard analysis pipeline interactively: select a muscle, enter your event timestamps, and the script handles preprocessing, MVC normalization, metric extraction, and visualization automatically.

## Requirements

- Python 3.8+
- NumPy
- Pandas
- SciPy
- Matplotlib

Install dependencies:

```bash
pip install numpy pandas scipy matplotlib
```

## Quick Start

```bash
python main.py
```

The script will prompt you for:

1. **Path to your `.mat` file** — the Noraxon export
2. **Muscle selection** — all available EMG channels are auto-discovered and listed
3. **MVC trial timestamps** — start/end times (in seconds) for each of the 3 MVC trials
4. **Baseline period** — start/end of the rest baseline segment
5. **Endurance task period** — start/end of the sustained contraction
6. **Visualization window** — defaults to covering all events with ±5 s padding; press Enter to accept or type custom bounds

## Pipeline Steps

### 1. Preprocessing

The raw EMG signal passes through three stages:

- **Bandpass filter** (20–450 Hz, 4th-order Butterworth, zero-phase) — removes motion artifacts and high-frequency noise
- **Notch filter** (60 Hz, Q = 30, zero-phase) — removes power-line interference
- **Full-wave rectification** — absolute value to produce a unipolar amplitude envelope

### 2. MVC Normalization

For each of the 3 MVC trials, the peak is computed as the mean of a ±250 ms window around the maximum value. The highest peak across all trials becomes the MVC reference. The entire signal is then expressed as **% MVC**.

### 3. Baseline Metrics

Within the baseline rest period, the script computes:

- **RMS** (% MVC) — root mean square of the normalized signal
- **Median Power Frequency** (Hz) — computed via Welch's method on the rectified (non-normalized) signal

### 4. Endurance Task Metrics

The endurance period is divided into non-overlapping **10-second windows**. For each window the same RMS and MPF metrics are computed. A final partial window is included if it contains ≥ 2 seconds of data.

## Outputs

All outputs are saved to a timestamped folder next to the input `.mat` file:

```
emg_results_<muscle>_<timestamp>/
├── emg_metrics.csv
├── viz_preprocessing_<muscle>.png
├── viz_psd_<muscle>.png
└── viz_mvc_trials_<muscle>.png
```

### CSV Columns

| Column | Description |
|---|---|
| `subject` | Subject identifier from the `.mat` file |
| `recording_date` | Original recording datetime |
| `date` / `time` | Parsed date and time components |
| `elapsed_s` | Seconds from recording start |
| `muscle` | Muscle / channel name |
| `phase` | `baseline` or `endurance` |
| `window_num` | Window index (0 = baseline, 1+ = endurance) |
| `window_start_s` / `window_end_s` | Window boundaries in seconds |
| `RMS_%MVC` | Root mean square (% MVC) |
| `MPF_Hz` | Median power frequency (Hz) |
| `MVC_uV` | MVC reference value (µV) |

### Visualizations

**Preprocessing plot** — four-panel figure showing the signal at each processing stage (raw → filtered → rectified → normalized). MVC trials, baseline, and endurance task regions are highlighted with colored overlays (orange, green, red).

**PSD comparison** — power spectral density before and after filtering, confirming removal of the 60 Hz line noise.

**MVC trials** — the three MVC trial segments plotted side-by-side with the MVC reference line.

## Configuration

Constants at the top of `main.py` can be adjusted:

| Parameter | Default | Description |
|---|---|---|
| `EMG_FS` | 2000 Hz | Sampling frequency |
| `BANDPASS_FREQ` | (20, 450) Hz | Bandpass cutoff frequencies |
| `NOTCH_FREQ` | 60 Hz | Power-line frequency (change to 50 for EU) |
| `WINDOW_SEC` | 10 s | Endurance task analysis window size |