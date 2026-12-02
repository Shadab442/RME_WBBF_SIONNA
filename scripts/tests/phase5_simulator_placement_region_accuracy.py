"""Non-anchor region inference with the simulator's own UE placement, three neighboring sectors.

num_ut is set to 2100 so each sector gets 10 clusters x 10 UEs. UE positions, clusters,
anchors and indoor/outdoor labels come from the simulator's HotspotDemandMobility.
The test population is the UEs whose cluster is in one of three sectors: sector 0 and
its two first-listed neighbors. Each sector uses its own radio map. Measurements come
from the full-network channel. Truth is distance to each UE's cluster sector site.
Bayesian (H = 2 dB, uniform prior, all candidates) vs Mahalanobis (nearest region).

Run: python scripts/tests/phase5_simulator_placement_region_accuracy.py
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from helpers.measurement.region_info_provider import bayesian_region_weights  # noqa: E402
from helpers.simulation_engine import SimulationEngine  # noqa: E402
from helpers.utils import load_config  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "..", "results", "tests", "phase5_simulator_placement_region_accuracy")
NUM_UT = 2100
NUM_INTERVALS = 30
SPLITS = [(130,), (120, 195), (110, 190), (100, 150, 220)]
BANDWIDTH_DB = 2.0
TILT_CHOICES = np.array([5, 7, 9, 11, 13, 15], dtype=float)
SEED = 0


def pick_sectors(engine) -> list:
    """Sector 0 plus its first two valid neighbors."""
    if os.environ.get("SECTOR0_ONLY") == "1":
        return [0]
    neighbors = [int(n) for n in np.asarray(engine.topology.neighbor_ids)[0].ravel() if int(n) >= 0 and int(n) != 0]
    return [0] + neighbors[:2]


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = load_config()
    cfg["topology"]["num_ut"] = NUM_UT
    cfg["simulation"]["num_tilt_control_intervals"] = NUM_INTERVALS
    torch.manual_seed(0)
    engine = SimulationEngine(cfg)
    rng = np.random.default_rng(SEED)
    sectors = pick_sectors(engine)
    print(f"sectors under test: {sectors}", flush=True)

    bs_xy_all = engine.topology.bs_loc[0, :, :2].detach().cpu().numpy()
    cell_dist = {s: np.linalg.norm(engine.grid_points[s] - bs_xy_all[s][None, :], axis=1) for s in sectors}
    cell_valid = {s: cell_dist[s] >= engine.topology.min_bs_ut_dist for s in sectors}

    # Accumulators per (split, method): hits and totals per true region, pooled over sectors and intervals.
    acc = {}
    for edges in SPLITS:
        for method in ("bayes_soft", "bayes_hard", "mahalanobis_hard"):
            acc[(edges, method)] = (np.zeros(len(edges) + 1), np.zeros(len(edges) + 1))

    for interval in range(NUM_INTERVALS):
        state = engine.step_environment(interval == NUM_INTERVALS - 1)
        member_group = engine.mobility.member_group_idx.detach().cpu().numpy()
        cluster_sector = np.asarray(engine.mobility.cluster_sector)[member_group]
        all_positions = engine.mobility.ut_loc.detach().cpu().numpy()[:, :2]
        all_anchor = np.asarray(engine.location_reporting_mask)
        tilt = rng.choice(TILT_CHOICES, size=engine.num_bs)
        power_w = engine.kpi_manager.resolve_power_at_tilt(state, tilt)[0]
        kpis = engine.kpi_manager.compute_ue_kpis(power_w[None, :, :])
        all_rsrp, all_sinr = kpis["rsrp_dbm"][0], kpis["sinr_db"][0]
        gt_rsrp_all, gt_sinr_all = engine.radio_map.evaluate(tilt)

        for s in sectors:
            sel = cluster_sector == s
            positions = all_positions[sel]
            anchor = all_anchor[sel]
            rsrp, sinr = all_rsrp[sel], all_sinr[sel]
            n = positions.shape[0]
            sector_idx = np.full(n, s)
            dist = np.linalg.norm(positions - bs_xy_all[s][None, :], axis=1)

            for edges in SPLITS:
                k = len(edges) + 1
                e = np.array(edges, dtype=float)
                truth = np.digitize(dist, e)
                cell_region_full = np.full((engine.num_bs, cell_dist[s].size), -1)
                cell_region_full[s] = np.where(cell_valid[s], np.digitize(cell_dist[s], e), -1)
                weights = bayesian_region_weights(
                    sector_idx, rsrp, sinr, anchor, np.where(anchor, truth, -1),
                    gt_rsrp_all, gt_sinr_all, cell_region_full, k, BANDWIDTH_DB)
                hard = np.where(anchor, truth, weights.argmax(axis=1))
                soft_hit = np.where(anchor, 1.0, weights[np.arange(n), truth])

                # Mahalanobis: region statistics from this sector's valid grid cells.
                cell_region = cell_region_full[s]
                valid = cell_valid[s]
                x = np.stack([rsrp, sinr], axis=1)
                d2 = np.full((n, k), np.inf)
                for r in range(k):
                    in_r = valid & (cell_region == r)
                    g = np.stack([gt_rsrp_all[s][in_r], gt_sinr_all[s][in_r]], axis=1)
                    mu = g.mean(axis=0)
                    cov = np.cov(g, rowvar=False) + 1e-6 * np.eye(2)
                    diff = x - mu
                    d2[:, r] = np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff)
                mahal = np.where(anchor, truth, d2.argmin(axis=1))

                for method, hit in (("bayes_soft", soft_hit), ("bayes_hard", (hard == truth).astype(float)),
                                    ("mahalanobis_hard", (mahal == truth).astype(float))):
                    hits, totals = acc[(edges, method)]
                    np.add.at(hits, truth, hit)
                    np.add.at(totals, truth, 1.0)

    rows = []
    for (edges, method), (hits, totals) in acc.items():
        populated = totals > 0
        balanced = float((hits[populated] / totals[populated]).mean())
        rows.append(dict(method=method, num_regions=len(edges) + 1, boundaries_m=" ".join(f"{x:.0f}" for x in edges),
                         accuracy=float(hits.sum() / totals.sum()), balanced_accuracy=balanced,
                         lift_over_chance=balanced - 1.0 / int(populated.sum()),
                         majority_baseline=float(totals.max() / totals.sum()), ue_count=int(totals.sum())))
    table = pd.DataFrame(rows)
    name = "sector0_accuracy.csv" if os.environ.get("SECTOR0_ONLY") == "1" else "three_sector_accuracy.csv"
    table.to_csv(os.path.join(OUT_DIR, name), index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
