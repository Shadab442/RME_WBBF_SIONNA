"""Single-sector non-anchor region inference test.

Places 100 non-anchor UEs uniformly over sector 0's valid footprint (grid cells at or
beyond min_bs_ut_dist, uniform within each cell). Each draw gives them fresh channel
draws and random sector tilts. They are served by sector 0 by construction, and only
sector 0's radio map is used. Truth is distance from sector 0's site. Uniform prior,
since there are no anchors. Compares soft posterior with hard argmax over the K-region
splits.

Run: python scripts/tests/phase5_single_sector_region_accuracy.py
"""

import os
import sys

import numpy as np
import pandas as pd
import torch
from sionna.phy import config as sionna_config  # noqa: E402
sionna_config.seed = 0  # Sionna's own generators drive channel sampling; torch.manual_seed alone does not fix them

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from helpers.measurement.region_info_provider import bayesian_region_weights  # noqa: E402
from helpers.simulation_engine import SimulationEngine  # noqa: E402
from helpers.utils import load_config  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "..", "results", "tests", "phase5_single_sector_region_accuracy")
SECTOR = 0
NUM_UES = 100
NUM_DRAWS = 20
TILT_CHOICES = np.array([5, 7, 9, 11, 13, 15], dtype=float)
SPLITS = [(130,), (120, 195), (110, 190), (100, 150, 220)]
BANDWIDTHS_DB = [0.5, 1.0, 2.0, 4.0, 8.0]
SEED = 0
# NEAR_FAR_ONLY=1: UEs only in near (< 120 m) or far (>= 195 m); scored on the 3-region split.
NEAR_FAR_ONLY = os.environ.get("NEAR_FAR_ONLY") == "1"
NEAR_FAR_CUTS_M = (120.0, 195.0)
if NEAR_FAR_ONLY:
    SPLITS = [NEAR_FAR_CUTS_M]


NUM_CLUSTERS = 10
CLUSTER_RADIUS_M = 20.0
# CLUSTERED=1: cluster centers uniform over the allowed footprint; members uniform within
# CLUSTER_RADIUS_M of their center (members outside the allowed footprint are resampled).
CLUSTERED = os.environ.get("CLUSTERED") == "1"
# BALANCED=1 (with CLUSTERED and NEAR_FAR_ONLY): 5 cluster centers in near, 5 in far.
BALANCED = os.environ.get("BALANCED") == "1"


def _allowed(d: np.ndarray, engine) -> np.ndarray:
    ok = d >= engine.topology.min_bs_ut_dist
    if NEAR_FAR_ONLY:
        ok &= (d < NEAR_FAR_CUTS_M[0]) | (d >= NEAR_FAR_CUTS_M[1])
    return ok


def sample_clustered_positions(engine, rng) -> np.ndarray:
    bs_xy = engine.topology.bs_loc[0, SECTOR, :2].detach().cpu().numpy()
    xy = engine.grid_points[SECTOR]
    cell_size = float(engine.config_cell_size_m)
    d_cells = np.linalg.norm(xy - bs_xy[None, :], axis=1)
    if BALANCED:
        near_cells = np.where(_allowed(d_cells, engine) & (d_cells < NEAR_FAR_CUTS_M[0]))[0]
        far_cells = np.where(_allowed(d_cells, engine) & (d_cells >= NEAR_FAR_CUTS_M[1]))[0]
        chosen = np.concatenate([rng.choice(near_cells, size=NUM_CLUSTERS // 2, replace=True),
                                 rng.choice(far_cells, size=NUM_CLUSTERS // 2, replace=True)])
    else:
        chosen = rng.choice(np.where(_allowed(d_cells, engine))[0], size=NUM_CLUSTERS, replace=True)
    centers = xy[chosen] + rng.uniform(-cell_size / 2, cell_size / 2, size=(NUM_CLUSTERS, 2))
    centers_per_ue = np.repeat(centers, NUM_UES // NUM_CLUSTERS, axis=0)
    positions = np.empty((NUM_UES, 2))
    pending = np.ones(NUM_UES, dtype=bool)
    while pending.any():
        n = int(pending.sum())
        radius = CLUSTER_RADIUS_M * np.sqrt(rng.uniform(size=n))
        angle = rng.uniform(0, 2 * np.pi, size=n)
        candidate = centers_per_ue[pending] + np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
        ok = _allowed(np.linalg.norm(candidate - bs_xy[None, :], axis=1), engine)
        idx = np.where(pending)[0]
        positions[idx[ok]] = candidate[ok]
        pending[idx[ok]] = False
    return positions


def sample_positions(engine, rng) -> np.ndarray:
    """NUM_UES points, uniform over sector SECTOR's valid footprint. Returns [NUM_UES, 2].

    With NEAR_FAR_ONLY, points landing in the mid band are resampled.
    """
    if CLUSTERED:
        return sample_clustered_positions(engine, rng)
    bs_xy = engine.topology.bs_loc[0, SECTOR, :2].detach().cpu().numpy()
    xy = engine.grid_points[SECTOR]
    valid = np.linalg.norm(xy - bs_xy[None, :], axis=1) >= engine.topology.min_bs_ut_dist
    if NEAR_FAR_ONLY:
        d = np.linalg.norm(xy - bs_xy[None, :], axis=1)
        valid &= (d < NEAR_FAR_CUTS_M[0]) | (d >= NEAR_FAR_CUTS_M[1])
    cells = rng.choice(np.where(valid)[0], size=NUM_UES, replace=True)
    cell_size = float(engine.config_cell_size_m)
    positions = xy[cells] + rng.uniform(-cell_size / 2, cell_size / 2, size=(NUM_UES, 2))
    if NEAR_FAR_ONLY:
        while True:
            dist = np.linalg.norm(positions - bs_xy[None, :], axis=1)
            bad = (dist >= NEAR_FAR_CUTS_M[0]) & (dist < NEAR_FAR_CUTS_M[1])
            if not bad.any():
                break
            positions[bad] = xy[rng.choice(cells[bad], size=int(bad.sum()))] + \
                rng.uniform(-cell_size / 2, cell_size / 2, size=(int(bad.sum()), 2))
    return positions


def draw_measurements(engine, positions, tilt) -> tuple:
    """Fresh channel draw for the placed UEs. Returns (rsrp_db, sinr_db) [NUM_UES]."""
    topo = engine.topology
    device, dtype = topo.bs_loc.device, topo.bs_loc.dtype
    ut = torch.tensor(np.concatenate([positions, np.full((NUM_UES, 1), engine.ut_height)], axis=1),
                      dtype=dtype, device=device).unsqueeze(0)
    bs_virtual = topo.mirror_bs_loc(ut)
    zeros = torch.zeros(1, NUM_UES, 3, dtype=dtype, device=device)
    in_state = torch.tensor(topo.block_label(positions), dtype=torch.bool, device=device).unsqueeze(0)
    engine.channel_model.set_topology(ut, topo.bs_loc, zeros, topo.bs_orientations,
                                      zeros, in_state, engine.force_los, bs_virtual)
    state = engine.large_scale_channel.generate_state()
    power_w = engine.kpi_manager.resolve_power_at_tilt(state, tilt)[0]
    kpis = engine.kpi_manager.compute_ue_kpis(power_w[None, :, :])
    return kpis["rsrp_dbm"][0], kpis["sinr_db"][0]


def score_mahalanobis(draws: list, engine, edges: np.ndarray) -> dict:
    """Baseline: assign each UE to the region with the smallest Mahalanobis distance.

    Each region's (RSRP, SINR) mean and covariance come from that region's grid cells
    of the same sector map at the draw's tilts. Hard nearest-region assignment; same
    oracle mid removal as the Bayesian rows when NEAR_FAR_ONLY is set.
    """
    k = len(edges) + 1
    bs_xy = engine.topology.bs_loc[0, SECTOR, :2].detach().cpu().numpy()
    cell_dist = np.linalg.norm(engine.grid_points[SECTOR] - bs_xy[None, :], axis=1)
    cell_region = np.where(cell_dist >= engine.topology.min_bs_ut_dist, np.digitize(cell_dist, edges), -1)
    hits = np.zeros(k)
    totals = np.zeros(k)
    for positions, rsrp, sinr, gt_rsrp, gt_sinr in draws:
        dist = np.linalg.norm(positions - bs_xy[None, :], axis=1)
        truth = np.digitize(dist, edges)
        d2 = np.full((NUM_UES, k), np.inf)
        x = np.stack([rsrp, sinr], axis=1)
        for r in range(k):
            if NEAR_FAR_ONLY and r == 1:
                continue
            cells = cell_region == r
            g = np.stack([gt_rsrp[SECTOR][cells], gt_sinr[SECTOR][cells]], axis=1)
            mu = g.mean(axis=0)
            cov = np.cov(g, rowvar=False) + 1e-6 * np.eye(2)
            diff = x - mu
            d2[:, r] = np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff)
        guess = d2.argmin(axis=1)
        np.add.at(hits, truth, (guess == truth).astype(float))
        np.add.at(totals, truth, 1.0)
    recall = hits / np.maximum(totals, 1)
    populated = totals > 0
    balanced = float(recall[populated].mean())
    return dict(num_regions=k, boundaries_m=" ".join(f"{e:.0f}" for e in edges),
                mode="mahalanobis_hard", bandwidth_db=np.nan,
                accuracy=float(hits.sum() / totals.sum()), balanced_accuracy=balanced,
                lift_over_chance=balanced - 1.0 / int(populated.sum()),
                majority_baseline=float(totals.max() / totals.sum()))


def score(draws: list, engine, edges: np.ndarray, mode: str, bandwidth_db: float) -> dict:
    k = len(edges) + 1
    bs_xy = engine.topology.bs_loc[0, SECTOR, :2].detach().cpu().numpy()
    cell_dist = np.linalg.norm(engine.grid_points[SECTOR] - bs_xy[None, :], axis=1)
    cell_region = np.full((engine.num_bs, cell_dist.size), -1)
    cell_region[SECTOR] = np.where(cell_dist >= engine.topology.min_bs_ut_dist, np.digitize(cell_dist, edges), -1)
    hits = np.zeros(k)
    totals = np.zeros(k)
    for positions, rsrp, sinr, gt_rsrp, gt_sinr in draws:
        dist = np.linalg.norm(positions - bs_xy[None, :], axis=1)
        truth = np.digitize(dist, edges)
        sector_idx = np.full(NUM_UES, SECTOR)
        non_anchor = np.zeros(NUM_UES, dtype=bool)
        weights = bayesian_region_weights(
            sector_idx, rsrp, sinr, non_anchor, np.full(NUM_UES, -1),
            gt_rsrp, gt_sinr, cell_region, k, bandwidth_db)
        if NEAR_FAR_ONLY:
            # Oracle diagnostic: the placement has no UEs in mid, so mid is removed as a candidate.
            weights[:, 1] = 0.0
            weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-300)
        if mode == "soft":
            hit = weights[np.arange(NUM_UES), truth]
            np.add.at(hits, truth, hit)
        else:
            guess = weights.argmax(axis=1)
            np.add.at(hits, truth, (guess == truth).astype(float))
        np.add.at(totals, truth, 1.0)
    recall = hits / np.maximum(totals, 1)
    populated = totals > 0  # regions with no true UEs have no recall and are left out
    balanced = float(recall[populated].mean())
    return dict(num_regions=k, boundaries_m=" ".join(f"{e:.0f}" for e in edges), mode=mode,
                bandwidth_db=bandwidth_db,
                accuracy=float(hits.sum() / totals.sum()), balanced_accuracy=balanced,
                lift_over_chance=balanced - 1.0 / int(populated.sum()),
                majority_baseline=float(totals.max() / totals.sum()))


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = load_config()
    cfg["simulation"]["num_tilt_control_intervals"] = 1
    if os.environ.get("DISABLE_SHADOW") == "1":
        cfg["channel"]["disable_shadow_fading"] = True  # diagnostic: removes per-draw shadowing
    torch.manual_seed(0)
    engine = SimulationEngine(cfg)
    engine.config_cell_size_m = cfg["topology"]["spatial_grid_cell_size_m"]
    rng = np.random.default_rng(SEED)

    draws = []
    for _ in range(NUM_DRAWS):
        positions = sample_positions(engine, rng)
        tilt = rng.choice(TILT_CHOICES, size=engine.num_bs)
        rsrp, sinr = draw_measurements(engine, positions, tilt)
        gt_rsrp, gt_sinr = engine.radio_map.evaluate(tilt)
        draws.append((positions, rsrp, sinr, gt_rsrp, gt_sinr))

    rows = []
    for bandwidth_db in BANDWIDTHS_DB:
        for edges in SPLITS:
            for mode in ("soft", "hard"):
                rows.append(score(draws, engine, np.array(edges, dtype=float), mode, bandwidth_db))
    for edges in SPLITS:
        rows.append(score_mahalanobis(draws, engine, np.array(edges, dtype=float)))
    table = pd.DataFrame(rows)
    suffix = ("_clustered" if CLUSTERED else "") + ("_near_far" if NEAR_FAR_ONLY else "") + \
        ("_noshadow" if os.environ.get("DISABLE_SHADOW") == "1" else "")
    table.to_csv(os.path.join(OUT_DIR, f"single_sector_accuracy{suffix}.csv"), index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
