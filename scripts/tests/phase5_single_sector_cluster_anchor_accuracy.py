"""Single-sector test with clustered UEs and cluster-level anchors, over many draws.

Each draw: 10 clusters x 10 UEs in sector 0 (cluster centers uniform over the valid
footprint, members uniform within 20 m). Two random clusters are anchors (their
region is known); the other eight clusters' UEs are non-anchors. Only non-anchors are
scored. Bayesian (H = 2 dB, uniform prior, all candidates) and Mahalanobis (nearest region).

Run: DISABLE_SHADOW=1 python scripts/tests/phase5_single_sector_cluster_anchor_accuracy.py
     (omit DISABLE_SHADOW for shadowing on)
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

os.environ["CLUSTERED"] = "1"
import phase5_single_sector_region_accuracy as t  # noqa: E402

from helpers.measurement.region_info_provider import bayesian_region_weights  # noqa: E402
from helpers.simulation_engine import SimulationEngine  # noqa: E402
from helpers.utils import load_config  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "..", "results", "tests", "phase5_single_sector_cluster_anchor_accuracy")
NUM_DRAWS = 20
ANCHOR_CLUSTERS = 2
SPLITS = [(130,), (120, 195), (110, 190), (100, 150, 220)]
BANDWIDTH_DB = 2.0
SEED = 0


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    shadow_off = os.environ.get("DISABLE_SHADOW") == "1"
    cfg = load_config()
    cfg["simulation"]["num_tilt_control_intervals"] = 1
    if shadow_off:
        cfg["channel"]["disable_shadow_fading"] = True
    torch.manual_seed(0)
    engine = SimulationEngine(cfg)
    engine.config_cell_size_m = cfg["topology"]["spatial_grid_cell_size_m"]
    rng = np.random.default_rng(SEED)

    bs_xy = engine.topology.bs_loc[0, t.SECTOR, :2].detach().cpu().numpy()
    cell_xy = engine.grid_points[t.SECTOR]
    cell_dist = np.linalg.norm(cell_xy - bs_xy[None, :], axis=1)
    valid = cell_dist >= engine.topology.min_bs_ut_dist

    acc = {}
    for edges in SPLITS:
        for method in ("bayes_soft", "bayes_hard", "mahalanobis_hard"):
            acc[(edges, method)] = (np.zeros(len(edges) + 1), np.zeros(len(edges) + 1))

    cluster_of_ue = np.arange(t.NUM_UES) // (t.NUM_UES // t.NUM_CLUSTERS)
    for _ in range(NUM_DRAWS):
        positions = t.sample_positions(engine, rng)
        anchor_clusters = rng.choice(t.NUM_CLUSTERS, size=ANCHOR_CLUSTERS, replace=False)
        anchor = np.isin(cluster_of_ue, anchor_clusters)
        tilt = rng.choice(t.TILT_CHOICES, size=engine.num_bs)
        rsrp, sinr = t.draw_measurements(engine, positions, tilt)
        gt_rsrp_all, gt_sinr_all = engine.radio_map.evaluate(tilt)
        gt_rsrp, gt_sinr = gt_rsrp_all[t.SECTOR], gt_sinr_all[t.SECTOR]
        dist = np.linalg.norm(positions - bs_xy[None, :], axis=1)
        sector_idx = np.full(t.NUM_UES, t.SECTOR)
        non = ~anchor

        for edges in SPLITS:
            k = len(edges) + 1
            e = np.array(edges, dtype=float)
            truth = np.digitize(dist, e)
            cell_region_full = np.full((engine.num_bs, cell_dist.size), -1)
            cell_region_full[t.SECTOR] = np.where(valid, np.digitize(cell_dist, e), -1)
            weights = bayesian_region_weights(
                sector_idx, rsrp, sinr, anchor, np.where(anchor, truth, -1),
                gt_rsrp_all, gt_sinr_all, cell_region_full, k, BANDWIDTH_DB)
            soft_hit = weights[np.arange(t.NUM_UES), truth][non]
            hard_hit = (weights.argmax(axis=1) == truth)[non].astype(float)

            x = np.stack([rsrp, sinr], axis=1)
            d2 = np.full((t.NUM_UES, k), np.inf)
            for r in range(k):
                in_r = valid & (cell_region_full[t.SECTOR] == r)
                g = np.stack([gt_rsrp[in_r], gt_sinr[in_r]], axis=1)
                mu = g.mean(axis=0)
                cov = np.cov(g, rowvar=False) + 1e-6 * np.eye(2)
                diff = x - mu
                d2[:, r] = np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff)
            mahal_hit = (d2.argmin(axis=1) == truth)[non].astype(float)

            tr = truth[non]
            for method, hit in (("bayes_soft", soft_hit), ("bayes_hard", hard_hit), ("mahalanobis_hard", mahal_hit)):
                hits, totals = acc[(edges, method)]
                np.add.at(hits, tr, hit)
                np.add.at(totals, tr, 1.0)

    rows = []
    for (edges, method), (hits, totals) in acc.items():
        populated = totals > 0
        balanced = float((hits[populated] / totals[populated]).mean())
        rows.append(dict(method=method, num_regions=len(edges) + 1,
                         boundaries_m=" ".join(f"{x:.0f}" for x in edges),
                         accuracy=float(hits.sum() / totals.sum()), balanced_accuracy=balanced,
                         lift_over_chance=balanced - 1.0 / int(populated.sum()),
                         majority_baseline=float(totals.max() / totals.sum()),
                         non_anchor_ue_count=int(totals.sum())))
    table = pd.DataFrame(rows)
    name = "cluster_anchor_noshadow.csv" if shadow_off else "cluster_anchor_shadow.csv"
    table.to_csv(os.path.join(OUT_DIR, name), index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
