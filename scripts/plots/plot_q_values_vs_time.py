"""Q-value vs. time, one curve per tilt action, averaged across sectors each interval.

Reads a run's diagnostics/experience_log.csv (q_values column, JSON-encoded per
decision). Run: python scripts/plots/plot_q_values_vs_time.py [run_subdir]
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "results")
RUN_SUBDIR = sys.argv[1] if len(sys.argv) > 1 else "main_rsrp-75_tx49"
CSV_PATH = os.path.join(RESULTS_ROOT, RUN_SUBDIR, "diagnostics", "experience_log.csv")
OUT_PATH = os.path.join(RESULTS_ROOT, f"{RUN_SUBDIR}_q_values_vs_time.png")

MOVING_AVERAGE_WINDOW = 1
DOWNTILT_SWEEP_DEG = np.arange(5, 14, 1)  # 5..13 deg, matches config.yaml's committed sweep


def moving_average(x, window):
    """Centered moving average, edge-padded so the output stays the same
    length as the input rather than biasing smoothed edges toward zero."""
    if window <= 1:
        return x
    pad_before = window // 2
    pad_after = window - 1 - pad_before
    padded = np.pad(x, (pad_before, pad_after), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=["q_values"])
df["q_values"] = df["q_values"].apply(json.loads)

num_actions = len(DOWNTILT_SWEEP_DEG)
num_intervals = int(df["interval"].max()) + 1
q_by_interval = np.full((num_intervals, num_actions), np.nan)
for interval, group in df.groupby("interval"):
    q_by_interval[interval] = np.mean(np.stack(group["q_values"].to_numpy()), axis=0)

interval_idx = np.arange(num_intervals)
colors = plt.cm.viridis(np.linspace(0, 1, num_actions))

fig, ax = plt.subplots(figsize=(12, 6.5))
for a in range(num_actions):
    smoothed = moving_average(q_by_interval[:, a], MOVING_AVERAGE_WINDOW)
    ax.plot(interval_idx, smoothed, label=f"{DOWNTILT_SWEEP_DEG[a]}°", color=colors[a])

ax.set_xlim(interval_idx[0], interval_idx[-1])
ax.set_xlabel("Tilt control interval")
ax.set_ylabel("Q-value (mean across sectors)")
ax.set_title(f"Q-value vs time per tilt action -- {RUN_SUBDIR}")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9, loc="best", ncol=3, title="Downtilt")
fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {OUT_PATH}")
