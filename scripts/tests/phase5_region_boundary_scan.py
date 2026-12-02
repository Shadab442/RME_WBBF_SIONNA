"""Boundary scan: best achievable non-anchor accuracy for K=2 and K=3 region splits.

Uses the anchor-prior posterior (H = 2 dB) on the same recorded intervals as
phase5_radio_map_region_accuracy_k.py. Tests whether any K=3 split beats the best K=2 split.

Run: python scripts/tests/phase5_region_boundary_scan.py
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase5_radio_map_region_accuracy_k import collect, score  # noqa: E402

from helpers.simulation_engine import SimulationEngine  # noqa: E402
from helpers.utils import load_config  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "..", "results", "tests", "phase5_region_boundary_scan")
CANDIDATES = np.arange(80, 281, 10, dtype=float)
MIN_SPACING_M = 30.0
BANDWIDTH_DB = 2.0


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = load_config()
    cfg["simulation"]["num_tilt_control_intervals"] = 60
    torch.manual_seed(0)
    engine = SimulationEngine(cfg)
    record = collect(engine)

    rows = []
    for edges in [(b,) for b in CANDIDATES]:
        acc, _ = score(record, engine, np.array(edges), BANDWIDTH_DB, use_prior=True)
        rows.append(dict(num_regions=2, boundaries_m=" ".join(f"{e:.0f}" for e in edges), accuracy=acc))
    for i, b1 in enumerate(CANDIDATES):
        for b2 in CANDIDATES[i + 1:]:
            if b2 - b1 < MIN_SPACING_M:
                continue
            acc, _ = score(record, engine, np.array([b1, b2]), BANDWIDTH_DB, use_prior=True)
            rows.append(dict(num_regions=3, boundaries_m=f"{b1:.0f} {b2:.0f}", accuracy=acc))

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "scan_by_boundary.csv"), index=False)
    for k in (2, 3):
        best = table[table["num_regions"] == k].sort_values("accuracy", ascending=False).head(3)
        print(f"K={k} best splits:")
        print(best.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
