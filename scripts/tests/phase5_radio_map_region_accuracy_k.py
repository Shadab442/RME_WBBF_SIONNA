"""Non-anchor region-inference accuracy versus the number of tilt-based regions K.

Region boundaries come from scripts/tests/phase5_tilt_region_count.py (regions_by_k.csv).
Truth for evaluation: each UE's region from its distance to its serving site.
Inference: bayesian_region_weights() from the ground-truth radio map (every grid cell
of each sector, evaluated at the interval's tilts). Non-anchor positions are never
passed to the inference; they only label the truth used for scoring.

Run: python scripts/tests/phase5_radio_map_region_accuracy_k.py
"""

import os

import numpy as np
import pandas as pd
import torch

from helpers.measurement.region_info_provider import bayesian_region_weights
from helpers.simulation_engine import SimulationEngine
from helpers.utils import load_config

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "..", "results", "tests", "phase5_radio_map_region_accuracy_k")
REGIONS_CSV = os.path.join(HERE, "..", "..", "results", "tests", "phase5_tilt_region_count", "regions_by_k.csv")

NUM_INTERVALS = 60
TILT_CHOICES = np.array([5, 7, 9, 11, 13, 15], dtype=float)
BANDWIDTHS_DB = [1.0, 2.0, 3.0, 5.0]
SEED = 0


def boundaries_for_k(regions: pd.DataFrame, k: int) -> np.ndarray:
    """Inner boundaries (K-1 values, meters) for the K-region split."""
    rows = regions[regions["num_regions"] == k].sort_values("region")
    return rows["upper_m"].to_numpy()[:-1]


def collect(engine: SimulationEngine) -> dict:
    """Record one run's measurements; every K and bandwidth is scored offline from these."""
    rng = np.random.default_rng(SEED)
    bs_xy = engine.topology.bs_loc[0, :, :2].detach().cpu().numpy()
    cell_dist = np.stack([np.linalg.norm(engine.grid_points[s] - bs_xy[s][None, :], axis=-1)
                          for s in range(engine.num_bs)])
    cell_valid = cell_dist >= engine.topology.min_bs_ut_dist
    record = {k: [] for k in ("serving", "dist", "anchor", "rsrp", "sinr", "gt_rsrp", "gt_sinr")}
    for interval in range(NUM_INTERVALS):
        state = engine.step_environment(interval == NUM_INTERVALS - 1)
        tilt = rng.choice(TILT_CHOICES, size=engine.num_bs)
        power_w = engine.kpi_manager.resolve_power_at_tilt(state, tilt)[0]
        kpis = engine.kpi_manager.compute_ue_kpis(power_w[None, :, :])
        serving = engine._resolve_serving_idx(power_w)
        ut_xy = engine.mobility.ut_loc.detach().cpu().numpy()[:, :2]
        record["serving"].append(serving)
        record["dist"].append(np.linalg.norm(ut_xy - bs_xy[serving], axis=1))
        record["anchor"].append(engine.location_reporting_mask.copy())
        record["rsrp"].append(kpis["rsrp_dbm"][0])
        record["sinr"].append(kpis["sinr_db"][0])
        gt_rsrp, gt_sinr = engine.radio_map.evaluate(tilt)
        record["gt_rsrp"].append(gt_rsrp)
        record["gt_sinr"].append(gt_sinr)
    record["cell_dist"] = cell_dist
    record["cell_valid"] = cell_valid
    return record


def anchor_prior(serving: np.ndarray, anchor: np.ndarray, truth: np.ndarray, k: int, num_bs: int) -> np.ndarray:
    """Per-sector region frequencies from anchors (known locations), add-one smoothed.

    :output: [num_bs, k] probabilities.
    """
    prior = np.ones((num_bs, k))
    for s in range(num_bs):
        prior[s] += np.bincount(truth[anchor & (serving == s)], minlength=k)
    return prior / prior.sum(axis=1, keepdims=True)


def score(record: dict, engine: SimulationEngine, edges: np.ndarray, bandwidth_db: float,
          use_prior: bool) -> tuple:
    """Return (accuracy, majority-class accuracy) over all non-anchor UEs.

    use_prior multiplies each non-anchor's uniform-prior posterior by its sector's
    anchor-based region frequency and renormalizes (equivalent to a non-uniform prior).
    """
    k = len(edges) + 1
    correct = total = majority_correct = 0
    for i in range(NUM_INTERVALS):
        serving, anchor = record["serving"][i], record["anchor"][i]
        truth = np.digitize(record["dist"][i], edges)
        cell_region = np.where(record["cell_valid"], np.digitize(record["cell_dist"], edges), -1)
        weights = bayesian_region_weights(
            serving, record["rsrp"][i], record["sinr"][i], anchor,
            np.where(anchor, truth, -1),  # anchors only; non-anchor truth never reaches inference
            record["gt_rsrp"][i], record["gt_sinr"][i], cell_region, k, bandwidth_db)
        non_anchor = ~anchor
        if use_prior:
            prior = anchor_prior(serving, anchor, truth, k, engine.num_bs)
            weights[non_anchor] *= prior[serving[non_anchor]]
            weights[non_anchor] /= weights[non_anchor].sum(axis=1, keepdims=True)
        guess = weights.argmax(axis=1)
        correct += int((guess[non_anchor] == truth[non_anchor]).sum())
        total += int(non_anchor.sum())
        majority_correct += int(np.bincount(truth[non_anchor], minlength=k).max())
    return correct / total, majority_correct / total


def main() -> None:
    regions = pd.read_csv(REGIONS_CSV)
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = load_config()
    cfg["simulation"]["num_tilt_control_intervals"] = NUM_INTERVALS
    torch.manual_seed(0)
    engine = SimulationEngine(cfg)
    record = collect(engine)

    rows = []
    for use_prior in (False, True):
        for k in range(1, 6):
            edges = boundaries_for_k(regions, k)
            for h in BANDWIDTHS_DB:
                acc, majority = score(record, engine, edges, h, use_prior)
                rows.append(dict(anchor_prior=use_prior, num_regions=k, bandwidth_db=h, accuracy=acc,
                                 majority_baseline=majority, boundaries_m=" ".join(f"{e:.0f}" for e in edges)))
                print(f"prior={use_prior!s:5} K={k} H={h:>4.1f} dB  accuracy={acc:.3f}  "
                      f"majority={majority:.3f}  boundaries={[round(float(e)) for e in edges]}", flush=True)
    out = os.path.join(OUT_DIR, "accuracy_by_k.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
