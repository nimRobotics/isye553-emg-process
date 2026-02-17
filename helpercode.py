from scipy.io import loadmat
import numpy as np
import matplotlib.pyplot as plt

data = loadmat(
    "2026-02-12-13-34_ISYE552.mat",
    simplify_cells=True,
    struct_as_record=False,
    squeeze_me=True,
)

record = data["record_2026_02_12_13_34_ISYE552"]

# --- Info ---
info = record["info"]
print(f"Subject: {info['last_name']}, Sex: {info['sex']}")
print(f"Date: {info['measurement_date']}")
print(f"Software: {info['created_with_version']}")

# --- Signals ---
signals = record["movements"]["sources"]["signals"]

# Build a clean dict of all channels
channels = {}
for key in signals:
    sig = signals[key]
    name = sig["name"]
    freq = sig["frequency"]
    emg_data = sig["data"]
    begin_time = sig["begin_time"]
    time = begin_time + np.arange(len(emg_data)) / freq  # timestamps in seconds

    channels[name] = {
        "data": emg_data,        # raw EMG in uV
        "time": time,            # timestamps in seconds
        "frequency": freq,       # sampling rate (2000 Hz)
        "units": sig["units"],   # uV
        "num_samples": sig["count"],
    }

# --- Access individual channels ---
for name, ch in channels.items():
    duration = ch["time"][-1] - ch["time"][0]
    print(f"{name}: {ch['num_samples']} samples, {ch['frequency']} Hz, {duration:.2f}s")

# --- Example: access a specific channel ---
biceps = channels["Ultium EMG 2-BICEPS BR. LT"]
print(f"\nBiceps data shape: {biceps['data'].shape}")
print(f"Biceps first 5 values (uV): {biceps['data'][:5]}")
print(f"Biceps sampling frequency: {biceps['frequency']} Hz")
print(f"Biceps duration: {biceps['time'][-1] - biceps['time'][0]:.2f} seconds")
print(f"Biceps time: {biceps['time'][:5]}")
print(f"Biceps time range: {biceps['time'][0]:.3f}s - {biceps['time'][-1]:.3f}s")


# plot with specific channels as subplots
channel_names = [
    # "Ultium EMG 2-LAT. TRICEPS LT", # P1 flexor
    # "Ultium EMG 2-EXT.CARP.ULN. LT", # P1 extensor
    "Ultium EMG 2-FLEX.CARP.U LT", # P2 extensor
    "Ultium EMG 2-FLEX.CARP.R LT", # P2 flexor
]

from datetime import datetime, timedelta, timezone
import matplotlib.dates as mdates

# Parse ISO date (UTC) and convert to US Central (UTC-6)
measurement_date_str = info["measurement_date"]  # "2026-02-12T19:34:07.352Z"
base_datetime_utc = datetime.fromisoformat(measurement_date_str.replace("Z", "+00:00"))
central_offset = timedelta(hours=-6)  # CST (use -5 for CDT if daylight saving)
base_datetime = base_datetime_utc + central_offset

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

for ax, name in zip(axes, channel_names):
    ch = channels[name]
    t_sec = ch["time"]
    data = ch["data"]

    ax.plot(t_sec, data, linewidth=0.5)
    ax.set_ylabel("EMG (µV)")
    ax.set_title(name.split("-")[-1].strip())
    ax.grid(True, alpha=0.3)

    # Secondary axis: US Central Time
    ax2 = ax.twiny()
    start_dt = base_datetime + timedelta(seconds=t_sec[0])
    end_dt = base_datetime + timedelta(seconds=t_sec[-1])
    ax2.set_xlim(mdates.date2num(start_dt), mdates.date2num(end_dt))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
    if ax is axes[0]:
        ax2.set_xlabel("Time (US Central)")
    else:
        ax2.tick_params(labeltop=False)

axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.show()
