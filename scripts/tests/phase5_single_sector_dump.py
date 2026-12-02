"""Per-UE and per-cell dump for the single-sector test (one draw).

Scenario: 100 UEs in sector 0, near (<120 m) or far (>=195 m) placement, 20 of them
anchors (known region), shadowing per DISABLE_SHADOW. Regions: near/mid/far with
boundaries 120/195 m. Bayesian (H = 2 dB, uniform prior, all three candidates) and
Mahalanobis (nearest region, all three candidates) infer each non-anchor's region.

Run: NEAR_FAR_ONLY=1 DISABLE_SHADOW=1 python scripts/tests/phase5_single_sector_dump.py
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import phase5_single_sector_region_accuracy as t  # noqa: E402  (reads NEAR_FAR_ONLY / DISABLE_SHADOW)

from helpers.measurement.region_info_provider import bayesian_region_weights  # noqa: E402
from helpers.simulation_engine import SimulationEngine  # noqa: E402
from helpers.utils import load_config  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "..", "results", "tests", "phase5_single_sector_region_accuracy", "dump")
EDGES = np.array([120.0, 195.0])
REGION_NAMES = ("near", "mid", "far")
NUM_ANCHORS = 20
BANDWIDTH_DB = 2.0
SEED = 0


ZONES3 = os.environ.get("ZONES3") == "1"
ZONE_BOUNDS_M = [(75.0, 120.0), (120.0, 195.0), (195.0, np.inf)]  # near, mid, far (min distance 75 m)
CLUSTERS_PER_ZONE = 3


def three_zone_positions(engine, rng, bs_xy, cell_dist) -> tuple:
    """9 non-anchor clusters (3 per zone) + 1 anchor cluster; every member stays in its cluster's zone.

    Cluster order: 0-2 near, 3-5 mid, 6-8 far, 9 anchor. Member offsets are uniform in the
    CLUSTER_RADIUS_M disk around the center, rejected until inside the zone bounds.
    """
    cell_size = float(engine.config_cell_size_m)
    xy = engine.grid_points[t.SECTOR]
    valid = cell_dist >= engine.topology.min_bs_ut_dist
    centers, zone_of_cluster = [], []
    for z, (lo, hi) in enumerate(ZONE_BOUNDS_M):
        cells = np.where(valid & (cell_dist >= lo) & (cell_dist < hi))[0]
        for c in rng.choice(cells, size=CLUSTERS_PER_ZONE, replace=True):
            centers.append(xy[c] + rng.uniform(-cell_size / 2, cell_size / 2, size=2))
            zone_of_cluster.append(z)
    anchor_cells = np.where(valid)[0]
    c = rng.choice(anchor_cells)
    anchor_center = xy[c] + rng.uniform(-cell_size / 2, cell_size / 2, size=2)
    anchor_zone = int(np.searchsorted([lo for lo, _ in ZONE_BOUNDS_M], cell_dist[c], side="right") - 1)
    centers.append(anchor_center)
    zone_of_cluster.append(anchor_zone)
    centers = np.array(centers)
    cluster_of_ue = np.arange(t.NUM_UES) // (t.NUM_UES // t.NUM_CLUSTERS)
    members = centers[cluster_of_ue]
    lo = np.array([ZONE_BOUNDS_M[zone_of_cluster[k]][0] for k in cluster_of_ue])
    hi = np.array([ZONE_BOUNDS_M[zone_of_cluster[k]][1] for k in cluster_of_ue])
    positions = np.empty((t.NUM_UES, 2))
    pending = np.ones(t.NUM_UES, dtype=bool)
    while pending.any():
        idx = np.where(pending)[0]
        radius = t.CLUSTER_RADIUS_M * np.sqrt(rng.uniform(size=idx.size))
        angle = rng.uniform(0, 2 * np.pi, size=idx.size)
        cand = members[idx] + np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
        d = np.linalg.norm(cand - bs_xy[None, :], axis=1)
        ok = (d >= lo[idx]) & (d < hi[idx])
        positions[idx[ok]] = cand[ok]
        pending[idx[ok]] = False
    return positions, cluster_of_ue, np.array(zone_of_cluster)


CONTROLLED = os.environ.get("CONTROLLED") == "1"
CONTROLLED_RADII_M = [75, 85, 95, 145, 155, 165, 225, 255, 275, 125]  # cluster 9 (125 m) is the anchor cluster
CONTROLLED_JITTER_DEG = 3.0


def controlled_positions(engine, rng, bs_xy) -> tuple:
    """Clusters at fixed radii near boresight (+/- CONTROLLED_JITTER_DEG); members stay in their zone."""
    xy = engine.grid_points[t.SECTOR]
    cell_dist = np.linalg.norm(xy - bs_xy[None, :], axis=1)
    valid = cell_dist >= engine.topology.min_bs_ut_dist
    boresight_vec = xy[valid].mean(axis=0) - bs_xy
    base_angle = np.arctan2(boresight_vec[1], boresight_vec[0])
    centers = []
    for r in CONTROLLED_RADII_M:
        ang = base_angle + np.deg2rad(rng.uniform(-CONTROLLED_JITTER_DEG, CONTROLLED_JITTER_DEG))
        centers.append(bs_xy + r * np.array([np.cos(ang), np.sin(ang)]))
    centers = np.array(centers)
    cluster_of_ue = np.arange(t.NUM_UES) // (t.NUM_UES // t.NUM_CLUSTERS)
    lo_c = np.array([ZONE_BOUNDS_M[0][0] if r < 120 else ZONE_BOUNDS_M[1][0] if r < 195 else ZONE_BOUNDS_M[2][0]
                     for r in CONTROLLED_RADII_M])
    hi_c = np.array([ZONE_BOUNDS_M[0][1] if r < 120 else ZONE_BOUNDS_M[1][1] if r < 195 else ZONE_BOUNDS_M[2][1]
                     for r in CONTROLLED_RADII_M])
    members = centers[cluster_of_ue]
    lo, hi = lo_c[cluster_of_ue], hi_c[cluster_of_ue]
    positions = np.empty((t.NUM_UES, 2))
    pending = np.ones(t.NUM_UES, dtype=bool)
    while pending.any():
        idx = np.where(pending)[0]
        radius = t.CLUSTER_RADIUS_M * np.sqrt(rng.uniform(size=idx.size))
        angle = rng.uniform(0, 2 * np.pi, size=idx.size)
        cand = members[idx] + np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
        d = np.linalg.norm(cand - bs_xy[None, :], axis=1)
        ok = (d >= lo[idx]) & (d < hi[idx])
        positions[idx[ok]] = cand[ok]
        pending[idx[ok]] = False
    print(f"boresight angle (deg)={np.rad2deg(base_angle):.1f}", flush=True)
    return positions, cluster_of_ue


SWEEP = os.environ.get("CONTROLLED_SWEEP") == "1"
SWEEP_RADII_M = list(range(80, 281, 20))
SWEEP_OFFSETS_DEG = [-40.0, -20.0, 0.0, 20.0, 40.0]
UES_PER_CLUSTER = 10


def sweep_positions(engine, rng, bs_xy) -> tuple:
    """One cluster per (radius, azimuth offset); members stay in their cluster's zone.

    Returns positions, cluster_of_ue, requested radius per cluster, azimuth offset per cluster.
    """
    xy = engine.grid_points[t.SECTOR]
    cell_dist = np.linalg.norm(xy - bs_xy[None, :], axis=1)
    valid = cell_dist >= engine.topology.min_bs_ut_dist
    boresight_vec = xy[valid].mean(axis=0) - bs_xy
    base_angle = np.arctan2(boresight_vec[1], boresight_vec[0])
    cluster_radius, cluster_offset, centers = [], [], []
    for r in SWEEP_RADII_M:
        for off in SWEEP_OFFSETS_DEG:
            ang = base_angle + np.deg2rad(off)
            centers.append(bs_xy + r * np.array([np.cos(ang), np.sin(ang)]))
            cluster_radius.append(r)
            cluster_offset.append(off)
    centers = np.array(centers)
    num_clusters = centers.shape[0]
    cluster_of_ue = np.arange(num_clusters * UES_PER_CLUSTER) // UES_PER_CLUSTER
    lo_c = np.array([ZONE_BOUNDS_M[0][0] if r < 120 else ZONE_BOUNDS_M[1][0] if r < 195 else ZONE_BOUNDS_M[2][0]
                     for r in cluster_radius])
    hi_c = np.array([ZONE_BOUNDS_M[0][1] if r < 120 else ZONE_BOUNDS_M[1][1] if r < 195 else ZONE_BOUNDS_M[2][1]
                     for r in cluster_radius])
    members = centers[cluster_of_ue]
    lo, hi = lo_c[cluster_of_ue], hi_c[cluster_of_ue]
    n = cluster_of_ue.size
    positions = np.empty((n, 2))
    pending = np.ones(n, dtype=bool)
    while pending.any():
        idx = np.where(pending)[0]
        radius = t.CLUSTER_RADIUS_M * np.sqrt(rng.uniform(size=idx.size))
        angle = rng.uniform(0, 2 * np.pi, size=idx.size)
        cand = members[idx] + np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
        d = np.linalg.norm(cand - bs_xy[None, :], axis=1)
        ok = (d >= lo[idx]) & (d < hi[idx])
        positions[idx[ok]] = cand[ok]
        pending[idx[ok]] = False
    return positions, cluster_of_ue, np.array(cluster_radius), np.array(cluster_offset)


def mahalanobis_d2(x, gt_rsrp, gt_sinr, cell_region, k) -> np.ndarray:
    d2 = np.full((x.shape[0], k), np.inf)
    for r in range(k):
        cells = cell_region == r
        g = np.stack([gt_rsrp[cells], gt_sinr[cells]], axis=1)
        mu = g.mean(axis=0)
        cov = np.cov(g, rowvar=False) + 1e-6 * np.eye(2)
        diff = x - mu
        d2[:, r] = np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff)
    return d2


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = load_config()
    cfg["simulation"]["num_tilt_control_intervals"] = 1
    if os.environ.get("DISABLE_SHADOW") == "1":
        cfg["channel"]["disable_shadow_fading"] = True
    torch.manual_seed(0)
    engine = SimulationEngine(cfg)
    engine.config_cell_size_m = cfg["topology"]["spatial_grid_cell_size_m"]
    rng = np.random.default_rng(SEED)
    k = len(EDGES) + 1

    bs_xy = engine.topology.bs_loc[0, t.SECTOR, :2].detach().cpu().numpy()
    if SWEEP:
        t.NUM_CLUSTERS = len(SWEEP_RADII_M) * len(SWEEP_OFFSETS_DEG)
        t.NUM_UES = t.NUM_CLUSTERS * UES_PER_CLUSTER
        positions, cluster_of_ue, sweep_radius, sweep_offset = sweep_positions(engine, rng, bs_xy)
    elif CONTROLLED:
        positions, cluster_of_ue = controlled_positions(engine, rng, bs_xy)
    elif ZONES3:
        positions, cluster_of_ue, _ = three_zone_positions(engine, rng, bs_xy, np.linalg.norm(
            engine.grid_points[t.SECTOR] - bs_xy[None, :], axis=1))
    else:
        positions = t.sample_positions(engine, rng)
    tilt = rng.choice(t.TILT_CHOICES, size=engine.num_bs)
    rsrp, sinr = t.draw_measurements(engine, positions, tilt)
    gt_rsrp_all, gt_sinr_all = engine.radio_map.evaluate(tilt)
    print(f"CHECK rsrp_sum={rsrp.sum():.6f} sinr_sum={sinr.sum():.6f} pos_sum={positions.sum():.6f} gt_sum={gt_rsrp_all.sum():.6f} tilt={tilt.tolist()}", flush=True)
    gt_rsrp, gt_sinr = gt_rsrp_all[t.SECTOR], gt_sinr_all[t.SECTOR]

    anchor = np.zeros(t.NUM_UES, dtype=bool)
    dist = np.linalg.norm(positions - bs_xy[None, :], axis=1)
    if SWEEP:
        anchor = np.zeros(t.NUM_UES, dtype=bool)  # sweep: all clusters are non-anchor
    elif CONTROLLED or ZONES3:
        anchor = cluster_of_ue == t.NUM_CLUSTERS - 1  # cluster 9 is the single anchor cluster
    elif t.CLUSTERED:
        # Anchor status is per cluster (as in the simulator): 2 of 10 clusters = 20 anchor UEs.
        cluster_of_ue = np.arange(t.NUM_UES) // (t.NUM_UES // t.NUM_CLUSTERS)
        if t.BALANCED:
            # One near and one far anchor cluster, so non-anchors split 40 near / 40 far.
            cluster_mean_dist = np.array([dist[cluster_of_ue == c].mean() for c in range(t.NUM_CLUSTERS)])
            near_cl = np.where(cluster_mean_dist < np.mean(t.NEAR_FAR_CUTS_M)) [0]
            far_cl = np.where(cluster_mean_dist >= np.mean(t.NEAR_FAR_CUTS_M))[0]
            anchor_clusters = np.array([rng.choice(near_cl), rng.choice(far_cl)])
        else:
            anchor_clusters = rng.choice(t.NUM_CLUSTERS, size=NUM_ANCHORS // (t.NUM_UES // t.NUM_CLUSTERS), replace=False)
        anchor = np.isin(cluster_of_ue, anchor_clusters)
    else:
        anchor[rng.choice(t.NUM_UES, size=NUM_ANCHORS, replace=False)] = True
    true_region = np.digitize(dist, EDGES)

    cell_xy = engine.grid_points[t.SECTOR]
    cell_dist = np.linalg.norm(cell_xy - bs_xy[None, :], axis=1)
    valid = cell_dist >= engine.topology.min_bs_ut_dist
    cell_region = np.where(valid, np.digitize(cell_dist, EDGES), -1)

    # Bayesian: all three candidates, uniform prior. Anchors carry their known region.
    full_region_map = np.full((engine.num_bs, cell_dist.size), -1)
    full_region_map[t.SECTOR] = cell_region
    bayes = bayesian_region_weights(
        np.full(t.NUM_UES, t.SECTOR), rsrp, sinr, anchor, np.where(anchor, true_region, -1),
        gt_rsrp_all, gt_sinr_all, full_region_map, k, BANDWIDTH_DB)
    bayes_guess = bayes.argmax(axis=1)

    if os.environ.get("BW_SWEEP") == "1":
        for h in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
            w = bayesian_region_weights(
                np.full(t.NUM_UES, t.SECTOR), rsrp, sinr, anchor, np.where(anchor, true_region, -1),
                gt_rsrp_all, gt_sinr_all, full_region_map, k, h)
            g = w.argmax(axis=1)
            nonanch = ~anchor
            per = {c: int(((true_region == i) & nonanch & (g == i)).sum()) for i, c in enumerate(REGION_NAMES)}
            tot = {c: int(((true_region == i) & nonanch).sum()) for i, c in enumerate(REGION_NAMES)}
            print(f"H={h:4.1f} dB  correct near/mid/far={per['near']}/{per['mid']}/{per['far']} of "
                  f"{tot['near']}/{tot['mid']}/{tot['far']}  total={sum(per.values())}/{int(nonanch.sum())}", flush=True)

    # Mahalanobis: nearest region by squared distance over all three candidates.
    x = np.stack([rsrp, sinr], axis=1)
    d2 = mahalanobis_d2(x, gt_rsrp[valid], gt_sinr[valid], cell_region[valid], k)
    mahal_guess = d2.argmin(axis=1)

    bayes_guess = np.where(anchor, true_region, bayes_guess)
    mahal_guess = np.where(anchor, true_region, mahal_guess)

    ues = pd.DataFrame({
        "ue_id": np.arange(t.NUM_UES),
        "cluster_id": np.arange(t.NUM_UES) // (t.NUM_UES // t.NUM_CLUSTERS) if (t.CLUSTERED or ZONES3 or CONTROLLED or SWEEP) else -1,
        "requested_radius_m": np.repeat(sweep_radius, UES_PER_CLUSTER) if SWEEP else np.nan,
        "azimuth_offset_deg": np.repeat(sweep_offset, UES_PER_CLUSTER) if SWEEP else np.nan,
        "group": np.where(anchor, "anchor", "non_anchor"),
        "x_m": positions[:, 0], "y_m": positions[:, 1], "dist_m": dist,
        "true_region": [REGION_NAMES[r] for r in true_region],
        "rsrp_dbm": rsrp, "sinr_db": sinr,
        "bayes_region": [REGION_NAMES[r] for r in bayes_guess],
        "bayes_p_near": bayes[:, 0], "bayes_p_mid": bayes[:, 1], "bayes_p_far": bayes[:, 2],
        "mahal_region": [REGION_NAMES[r] for r in mahal_guess],
        "mahal_d2_near": d2[:, 0], "mahal_d2_mid": d2[:, 1], "mahal_d2_far": d2[:, 2],
    })
    suffix = ("_sweep" if SWEEP else "") + ("_controlled" if CONTROLLED else "") + ("_3zones" if ZONES3 else "") + ("_clustered" if t.CLUSTERED else "") + ("_balanced" if t.BALANCED else "")
    ues.to_csv(os.path.join(OUT_DIR, f"ues{suffix}.csv"), index=False)

    cells = pd.DataFrame({
        "cell_id": np.arange(cell_xy.shape[0]), "x_m": cell_xy[:, 0], "y_m": cell_xy[:, 1],
        "dist_m": cell_dist, "valid": valid,
        "region": [REGION_NAMES[r] if r >= 0 else "excluded" for r in cell_region],
        "gt_rsrp_dbm": gt_rsrp, "gt_sinr_db": gt_sinr,
    })
    cells.to_csv(os.path.join(OUT_DIR, f"grid_cells{suffix}.csv"), index=False)

    ng = ues[ues["group"] == "non_anchor"]
    summary = {
        "non_anchor_count": len(ng),
        "anchor_count": int((ues["group"] == "anchor").sum()),
        "valid_grid_cells": int(valid.sum()),
        "bayes_accuracy_non_anchor": float((ng["bayes_region"] == ng["true_region"]).mean()),
        "mahal_accuracy_non_anchor": float((ng["mahal_region"] == ng["true_region"]).mean()),
    }
    print(summary, flush=True)
    print(pd.crosstab(ng["true_region"], ng["bayes_region"]).to_string(), flush=True)
    print(pd.crosstab(ng["true_region"], ng["mahal_region"]).to_string(), flush=True)
    print(f"Saved: {os.path.join(OUT_DIR, f'ues{suffix}.csv')}")
    print(f"Saved: {os.path.join(OUT_DIR, f'grid_cells{suffix}.csv')}")


if __name__ == "__main__":
    main()
