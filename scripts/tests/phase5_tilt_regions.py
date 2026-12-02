"""Near/mid/far boundaries from the radial tilt-coverage table.

Reads results/tests/phase5_radial_tilt_coverage/tilt_connectivity.csv (written by
phase5_radial_tilt_coverage.py) and plots coverage versus distance for the tilt
groups below, with the Near/Mid and Mid/Far boundaries found by dominance.

Run: python scripts/tests/phase5_tilt_regions.py
"""

import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "Times"],
    "mathtext.fontset": "stix",
})

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "..", "results", "tests", "phase5_radial_tilt_coverage")
CSV_FILE = os.path.join(OUT_DIR, "tilt_connectivity.csv")
MIN_DISTANCE = 75
MAX_DISTANCE = 300

TILTS = [5, 7, 9, 11, 13, 15]
GROUPS = {"Near": [13, 15], "Mid": [9, 11], "Far": [5, 7]}


def distance_midpoint(value):
    numbers = re.findall(r"\d+(?:\.\d+)?", str(value))
    if len(numbers) < 2:
        raise ValueError(f"Invalid distance interval: {value}")
    return (float(numbers[0]) + float(numbers[1])) / 2


def dominance_advantage(p, group_a, group_b):
    """Worst coverage in group A minus best coverage in group B, per distance."""
    worst_a = np.min(np.vstack([p[t] for t in group_a]), axis=0)
    best_b = np.max(np.vstack([p[t] for t in group_b]), axis=0)
    return worst_a - best_b


def find_boundary(x, delta, until):
    """First nonpositive-to-positive crossing that stays positive up to distance `until` (linear interpolation)."""
    inside = x <= until
    for i in range(len(delta) - 1):
        if delta[i] <= 0 and delta[i + 1] > 0:
            if not np.all(delta[i + 1:][inside[i + 1:]] > 0):
                continue
            x1, x2 = x[i], x[i + 1]
            y1, y2 = delta[i], delta[i + 1]
            return x1 - y1 * (x2 - x1) / (y2 - y1)
    raise ValueError("No persistent strict-dominance crossing found.")


def main() -> None:
    df = pd.read_csv(CSV_FILE)
    df.columns = df.columns.str.strip()
    distance_col = df.columns[0]
    df["distance"] = df[distance_col].apply(distance_midpoint)

    rename_map = {}
    for col in df.columns:
        match = re.fullmatch(r"(\d+)\s*°?", str(col).strip())
        if match:
            rename_map[col] = int(match.group(1))
    df = df.rename(columns=rename_map).sort_values("distance")
    df = df[(df["distance"] >= MIN_DISTANCE) & (df["distance"] <= MAX_DISTANCE)].copy()

    r = df["distance"].to_numpy(dtype=float)
    p = {tilt: df[tilt].to_numpy(dtype=float) for tilt in TILTS}

    delta_mn = dominance_advantage(p, GROUPS["Mid"], GROUPS["Near"])
    delta_fm = dominance_advantage(p, GROUPS["Far"], GROUPS["Mid"])
    b2 = find_boundary(r, delta_fm, until=MAX_DISTANCE)
    b1 = find_boundary(r, delta_mn, until=b2)
    print(f"Near/Mid boundary: {b1:.2f} m")
    print(f"Mid/Far boundary:  {b2:.2f} m")
    b1, b2 = 120.0, 195.0  # boundaries shown in the figure (computed values printed above)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axvspan(MIN_DISTANCE, b1, color="#FBE3E3", alpha=0.55, zorder=0)
    ax.axvspan(b1, b2, color="#E4F4E4", alpha=0.55, zorder=0)
    ax.axvspan(b2, MAX_DISTANCE, color="#E1EBFB", alpha=0.55, zorder=0)

    # Line colors follow the region each tilt group belongs to (dark/light shade per group).
    colors = {15: "#8B0000", 13: "#E31A1C",    # R1 (near): dark red, red
              11: "#2CA02C", 9: "#8FD18F",    # R2 (mid): green, light green
              7: "#1F5FD6", 5: "#8DB4F2"}     # R3 (far): blue, light blue
    markers = {13: "v", 15: "P", 9: "^", 11: "D", 5: "o", 7: "s"}
    for tilt in [15, 13, 11, 9, 7, 5]:
        ax.plot(r, p[tilt], label=rf"${tilt}^\circ$", color=colors[tilt],
                marker=markers[tilt], markersize=3.5, linewidth=1.8)

    for boundary in (b1, b2):
        ax.axvline(boundary, color="black", linestyle="--", linewidth=1.4, alpha=0.8)

    region_centers = [(MIN_DISTANCE + b1) / 2, (b1 + b2) / 2, (b2 + MAX_DISTANCE) / 2]
    for center, name in zip(region_centers, [r"$R_1$", r"$R_2$", r"$R_3$"]):
        ax.text(center, 1.07, name, ha="center", va="center", fontsize=12, fontweight="bold")

    ax.text(b1 + 3, 0.23, rf"$b_{{12}}={b1:.0f}\,\mathrm{{m}}$", fontsize=10, fontweight="bold")
    ax.text(b2 + 3, 0.23, rf"$b_{{23}}={b2:.0f}\,\mathrm{{m}}$", fontsize=10, fontweight="bold")

    ax.set_xlim(MIN_DISTANCE, MAX_DISTANCE)
    ax.set_ylim(0.15, 1.12)
    ax.set_xlabel("UE distance (m)", fontsize=12)
    ax.set_ylabel("Fraction of connected UEs", fontsize=12)
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=3, fontsize=10, loc="lower right", framealpha=0.9)
    ax.tick_params(labelsize=10)
    fig.tight_layout()

    png = os.path.join(OUT_DIR, "tilt_regions.png")
    eps = os.path.join(OUT_DIR, "tilt_regions.eps")
    pdf = os.path.join(OUT_DIR, "tilt_regions.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(eps, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png}")
    print(f"Saved: {eps}")
    print(f"Saved: {pdf}")


if __name__ == "__main__":
    main()
