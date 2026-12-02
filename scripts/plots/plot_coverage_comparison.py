"""General coverage-vs-time comparison plotter, driven by a JSON spec instead
of being a new hardcoded script per comparison. Replaces 7 near-duplicate
scripts that differed only in which result directories/columns/labels were
hardcoded -- each one's series list is now a spec file under specs/.

Spec schema (see specs/*.json for real examples):
  {
    "moving_average_window": 25,
    "x_max": null,                 // optional interval cutoff
    "y_axis": "coverage",          // "coverage" or "ue_count" (needs num_ut)
    "num_ut": null,                // required if y_axis == "ue_count"
    "legend": {"loc": "lower right", "fontsize": 9, "ncol": 1},
    "figures": [
      {
        "title": "...",           // null omits the title
        "out_name": "my_plot",    // saved to results/<out_name>.png
        "series": [
          {"label": "...", "subdir": "main_foo", "column": "coverage_drl",
           "color": "tab:blue", "linestyle": "-", "linewidth": null}
        ]
      }
    ]
  }

Run: python scripts/plots/plot_coverage_comparison.py specs/<name>.json
"""

import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

RESULTS_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "results")


def moving_average(x, window):
    """Centered moving average. Near either edge the window shrinks to
    whatever data is actually available instead of padding with a repeated
    edge value -- edge-padding let a single outlier interval at the very
    start/end dominate up to half the window, showing up as a false
    up/down-turn in the plotted tail that isn't in the underlying data."""
    if window <= 1:
        return x
    n = len(x)
    pad_before = window // 2
    pad_after = window - 1 - pad_before
    cumsum = np.concatenate(([0.0], np.cumsum(x)))
    lo = np.clip(np.arange(n) - pad_before, 0, n)
    hi = np.clip(np.arange(n) + pad_after + 1, 0, n)
    return (cumsum[hi] - cumsum[lo]) / (hi - lo)


def run_spec(spec_path: str) -> None:
    with open(spec_path) as f:
        spec = json.load(f)

    window = spec.get("moving_average_window", 25)
    x_max = spec.get("x_max")
    y_axis = spec.get("y_axis", "coverage")
    num_ut = spec.get("num_ut")
    legend_kwargs = spec.get("legend", {"loc": "lower right", "fontsize": 9})

    for figure in spec["figures"]:
        series_list = []
        for s in figure["series"]:
            data = np.load(os.path.join(RESULTS_ROOT, s["subdir"], "data.npz"))
            series_list.append((s["label"], data[s["column"]], s.get("color"),
                               s.get("linestyle", "-"), s.get("linewidth")))

        num_intervals = len(series_list[0][1])
        interval_idx = np.arange(num_intervals)

        fig, ax = plt.subplots(figsize=(12, 6.5))
        for label, series, color, ls, lw in series_list:
            smoothed = moving_average(series, window)
            if y_axis == "ue_count":
                smoothed = smoothed * num_ut
            ax.plot(interval_idx, smoothed, label=label, color=color, linestyle=ls,
                   linewidth=lw if lw is not None else (2.2 if ls == "-" else 1.8))

        ax.set_xlim(interval_idx[0], x_max if x_max is not None else interval_idx[-1])
        ax.set_xlabel("Tilt control interval")
        ax.set_ylabel("UEs covered" if y_axis == "ue_count" else "Coverage (SINR > threshold)")
        if figure.get("title"):
            ax.set_title(figure["title"])
        ax.grid(True, alpha=0.3)
        ax.legend(**legend_kwargs)

        out_path = os.path.join(RESULTS_ROOT, f"{figure['out_name']}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")
        print("Mean coverage (full run / steady-state last 50):")
        for label, series, *_ in series_list:
            print(f"  {label:28s} full={series.mean():.4f} steady={series[-50:].mean():.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <spec.json>")
        sys.exit(1)
    spec_arg = sys.argv[1]
    spec_path = spec_arg if os.path.isabs(spec_arg) or os.path.exists(spec_arg) \
        else os.path.join(os.path.dirname(__file__), spec_arg)
    run_spec(spec_path)
