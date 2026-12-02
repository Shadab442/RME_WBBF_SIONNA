"""Coverage versus radial distance from sector 0, for each sector 0 tilt.

UEs sit on a fixed GRID_M x GRID_M grid, one UE per cell centre, restricted to
sector 0's wedge and to each distance bin. Equal cell areas give uniform UE
density across bins. Only sector 0's tilt changes; all other sectors stay at
NOMINAL_TILT_DEG. Coverage uses the simulator's rule: SINR > coverage_threshold_db
and serving RSRP > rsrp_threshold_dbm. Indoor flags are redrawn each interval.

Run: PYTHONPATH=. python scripts/tests/phase5_radial_tilt_coverage.py
"""

import os

import numpy as np
import torch

from helpers.simulation_engine import SimulationEngine
from helpers.utils import load_config

TILTS_DEG = tuple(range(3, 22, 2))
NOMINAL_TILT_DEG = 9.0
BIN_EDGES_M = np.arange(0, 301, 10)
GRID_M = 10.0
INDOOR_PROB = 0.8
NUM_INTERVALS = 200
SEED = 0


def grid_points_by_bin(bs_xy, theta_start, theta_span, bin_edges, min_dist, z):
    """Cell centres of a GRID_M grid inside sector 0's wedge, with their distance-bin index."""
    extent = bin_edges[-1]
    centres = np.arange(-extent, extent + GRID_M, GRID_M) + GRID_M / 2
    gx, gy = np.meshgrid(centres, centres)
    rel = np.stack([gx.ravel(), gy.ravel()], axis=1)
    dist = np.linalg.norm(rel, axis=1)
    angle = np.mod(np.arctan2(rel[:, 1], rel[:, 0]) - theta_start, 2 * np.pi)
    in_wedge = angle <= theta_span
    bin_idx = np.digitize(dist, bin_edges) - 1
    keep = in_wedge & (bin_idx >= 0) & (bin_idx < len(bin_edges) - 1) & (dist >= min_dist)
    xy = rel[keep] + bs_xy[None, :]
    xyz = np.concatenate([xy, np.full((xy.shape[0], 1), z)], axis=1)
    return xyz, bin_idx[keep]


def main() -> None:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    cfg = load_config()
    engine = SimulationEngine(cfg)
    device = engine.topology.bs_loc.device
    engine.los_state_persistence = None

    bs0_xy, e1, e2 = engine.topology.sector_basis(0)
    theta_1, theta_2 = np.arctan2(e1[1], e1[0]), np.arctan2(e2[1], e2[0])
    theta_span = (theta_2 - theta_1 + np.pi) % (2 * np.pi) - np.pi
    theta_start = theta_1 if theta_span >= 0 else theta_2
    theta_span = abs(theta_span)

    ut_xyz, ut_bin = grid_points_by_bin(bs0_xy, theta_start, theta_span, BIN_EDGES_M,
                                        min_dist=float(engine.topology.min_bs_ut_dist),
                                        z=float(cfg["topology"]["ut_height"]))
    num_bins = len(BIN_EDGES_M) - 1
    per_bin = np.bincount(ut_bin, minlength=num_bins)
    ut_loc = torch.as_tensor(ut_xyz, dtype=torch.float32, device=device).unsqueeze(0)
    bs_virtual_loc = engine.topology.mirror_bs_loc(ut_loc)
    coverage_sum = np.zeros((num_bins, len(TILTS_DEG)))

    for _ in range(NUM_INTERVALS):
        engine.in_state = torch.as_tensor(rng.uniform(size=ut_xyz.shape[0]) < INDOOR_PROB,
                                          dtype=torch.bool, device=device).unsqueeze(0)
        engine.channel_model.set_topology(
            ut_loc, engine.topology.bs_loc, engine.ut_orientations, engine.topology.bs_orientations,
            engine.ut_velocities, engine.in_state, engine.force_los, bs_virtual_loc,
        )
        state = engine.large_scale_channel.generate_state()

        for j, tilt in enumerate(TILTS_DEG):
            tilts = np.full(engine.num_bs, NOMINAL_TILT_DEG)
            tilts[0] = tilt
            power_w = engine.kpi_manager.resolve_power_at_tilt(state, tilts)[0]
            kpis = engine.kpi_manager.compute_ue_kpis(power_w[None, :, :])
            covered = (kpis["sinr_db"][0] > engine.coverage_threshold_db) & \
                      (kpis["rsrp_dbm"][0] > engine.rsrp_threshold_dbm)
            for b in range(num_bins):
                coverage_sum[b, j] += covered[ut_bin == b].sum()

    print(f"Coverage by radial distance from sector 0, {GRID_M:g} m x {GRID_M:g} m UE grid "
          f"(one UE per cell, sector 0 wedge)")
    print(f"Other sectors at {NOMINAL_TILT_DEG:g} deg. Averaged over {NUM_INTERVALS} intervals, seed {SEED}.")
    print("Distance".ljust(12) + "".join(f"{t:>8}°" for t in TILTS_DEG) + "    grid UEs")
    rows = []
    for b in range(num_bins):
        label = f"{BIN_EDGES_M[b]}–{BIN_EDGES_M[b + 1]} m"
        values = [coverage_sum[b, j] / (per_bin[b] * NUM_INTERVALS) if per_bin[b] else np.nan
                  for j in range(len(TILTS_DEG))]
        row = "".join(f"{v:>9.2f}" if per_bin[b] else f"{'n/a':>9}" for v in values)
        print(f"{label:<12}{row}    {per_bin[b]:>8d}")
        if per_bin[b]:
            rows.append([label] + values)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "tests", "phase5_radial_tilt_coverage")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "tilt_connectivity.csv")
    with open(path, "w", encoding="utf-8") as f:
        f.write("Distance," + ",".join(f"{t}°" for t in TILTS_DEG) + "\n")
        for row in rows:
            f.write(row[0] + "," + ",".join(f"{v:.4f}" for v in row[1:]) + "\n")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
