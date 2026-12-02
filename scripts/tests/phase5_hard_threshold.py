"""Hard versus soft non-anchor region decisions, with an optional confidence threshold.

Soft: the posterior (with anchor prior) is used as weights, as in the implementation.
Hard(tau): each non-anchor is assigned to its posterior argmax with weight 1. A UE whose
top posterior is below tau is dropped (no region assigned). Scores use only assigned UEs,
and report the assigned share so dropping cannot inflate accuracy silently.

Run: python scripts/tests/phase5_hard_threshold.py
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

OUT_DIR = os.path.join(HERE, "..", "..", "results", "tests", "phase5_hard_threshold")
SPLITS = [(130,), (120, 195), (110, 190), (100, 150, 220)]
MODES = [("soft", None), ("hard", 0.0), ("hard", 0.6), ("hard", 0.8), ("hard", 0.9)]
BANDWIDTH_DB = 2.0
NUM_INTERVALS = 60


def score(record: dict, engine: SimulationEngine, edges: np.ndarray, mode: str, tau) -> dict:
    k = len(edges) + 1
    hits = np.zeros(k)
    totals = np.zeros(k)
    assigned = eligible = 0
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

        post = weights[non_anchor]
        true_ids = truth[non_anchor]
        eligible += post.shape[0]
        if mode == "soft":
            guess = post.argmax(axis=1)
            keep = np.ones(post.shape[0], dtype=bool)
            # Soft: the score is the expected correct weight, not a single guess.
            hit = post[np.arange(post.shape[0]), true_ids]
            np.add.at(hits, true_ids, hit)
            np.add.at(totals, true_ids, 1.0)
            assigned += post.shape[0]
            continue
        keep = post.max(axis=1) >= tau
        guess = post.argmax(axis=1)
        hit = (guess == true_ids) & keep
        np.add.at(hits, true_ids[keep], (guess == true_ids)[keep].astype(float))
        np.add.at(totals, true_ids[keep], 1.0)
        assigned += int(keep.sum())

    recall = hits / np.maximum(totals, 1)
    return dict(
        num_regions=k,
        boundaries_m=" ".join(f"{e:.0f}" for e in edges),
        mode=mode if tau is None else f"hard tau={tau}",
        assigned_share=assigned / eligible,
        accuracy_on_assigned=float(hits.sum() / max(totals.sum(), 1)),
        balanced_accuracy=float(recall.mean()),
        lift_over_chance=float(recall.mean()) - 1.0 / k,
    )


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = load_config()
    cfg["simulation"]["num_tilt_control_intervals"] = NUM_INTERVALS
    torch.manual_seed(0)
    engine = SimulationEngine(cfg)
    record = collect(engine)
    rows = []
    for edges in SPLITS:
        for mode, tau in MODES:
            rows.append(score(record, engine, np.array(edges, dtype=float), mode, tau))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "hard_vs_soft.csv"), index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
