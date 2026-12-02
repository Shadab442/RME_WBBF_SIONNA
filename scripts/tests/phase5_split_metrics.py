"""Rescore candidate region splits with balanced accuracy, using the anchor prior (H = 2 dB).

Balanced accuracy averages per-region recall, so an imbalanced split cannot score well
by predicting its dominant region. Chance level is 1/K.

Run: python scripts/tests/phase5_split_metrics.py
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase5_radio_map_region_accuracy_k import anchor_prior, collect  # noqa: E402

from helpers.measurement.region_info_provider import bayesian_region_weights  # noqa: E402
from helpers.simulation_engine import SimulationEngine  # noqa: E402
from helpers.utils import load_config  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "..", "results", "tests", "phase5_split_metrics")
SPLITS = [(130,), (125,), (120,), (80,), (110, 190), (125, 195), (120, 195), (80, 110)]
BANDWIDTH_DB = 2.0
NUM_INTERVALS = 60


def score_split(record: dict, engine: SimulationEngine, edges: np.ndarray) -> dict:
    k = len(edges) + 1
    correct = total = 0
    recall_hits = np.zeros(k)
    recall_total = np.zeros(k)
    for i in range(NUM_INTERVALS):
        serving, anchor = record["serving"][i], record["anchor"][i]
        truth = np.digitize(record["dist"][i], edges)
        cell_region = np.where(record["cell_valid"], np.digitize(record["cell_dist"], edges), -1)
        weights = bayesian_region_weights(
            serving, record["rsrp"][i], record["sinr"][i], anchor,
            np.where(anchor, truth, -1),
            record["gt_rsrp"][i], record["gt_sinr"][i], cell_region, k, BANDWIDTH_DB)
        non_anchor = ~anchor
        prior = anchor_prior(serving, anchor, truth, k, engine.num_bs)
        weights[non_anchor] *= prior[serving[non_anchor]]
        weights[non_anchor] /= weights[non_anchor].sum(axis=1, keepdims=True)
        guess = weights.argmax(axis=1)
        hit = guess[non_anchor] == truth[non_anchor]
        correct += int(hit.sum())
        total += int(non_anchor.sum())
        np.add.at(recall_hits, truth[non_anchor], hit.astype(float))
        np.add.at(recall_total, truth[non_anchor], 1.0)
    recall = recall_hits / np.maximum(recall_total, 1)
    majority = np.bincount(np.concatenate([np.digitize(record["dist"][i], edges)[record["anchor"][i] == False]
                                           for i in range(NUM_INTERVALS)]), minlength=k)
    return dict(
        num_regions=k,
        boundaries_m=" ".join(f"{e:.0f}" for e in edges),
        accuracy=correct / total,
        balanced_accuracy=float(recall.mean()),
        chance=1.0 / k,
        lift_over_chance=float(recall.mean()) - 1.0 / k,
        majority_baseline=majority.max() / majority.sum(),
        region_recall=" ".join(f"{r:.2f}" for r in recall),
        region_share=" ".join(f"{s:.2f}" for s in majority / majority.sum()),
    )


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = load_config()
    cfg["simulation"]["num_tilt_control_intervals"] = NUM_INTERVALS
    torch.manual_seed(0)
    engine = SimulationEngine(cfg)
    record = collect(engine)
    rows = [score_split(record, engine, np.array(edges, dtype=float)) for edges in SPLITS]
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "split_metrics.csv"), index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
