"""Verification: how many of a sector's spatial-grid locations are
actually SENSITIVE to that sector's own tilt choice -- i.e. the coverage
outcome (SINR > threshold) at that location flips somewhere across the
candidate tilts, holding every other sector fixed -- versus locations
whose outcome would be the same no matter which tilt is picked.

Evaluates the FIXED grid-cell centers directly (CellularTopology.build_sector_rhombus_grid),
not UEs sampled via mobility -- deliberately, for two reasons: (1) mobility
only samples wherever UEs happen to wander, an incomplete and biased view
of the 36 canonical locations; (2) shadow fading is a fresh random draw
every time the channel model is queried, even at a fixed location, so a
single mobility-driven visit is one noisy sample, not a reliable read on
whether that LOCATION is actually sensitive. This script instead draws
N_REALIZATIONS independent shadow-fading realizations per grid point and
reports the FLIP RATE (fraction of realizations where the outcome
changed), not just whether it ever happened once -- "ever flipped" turns
out to be a near-meaningless bar (any location near a plausible SINR range
will occasionally cross a threshold by chance given enough draws); the
flip RATE is what actually answers "does tilt matter here."

Originally informed top_k_neighbor's top_k_locations config value (see
project_drl_state_taxonomy_v2 memory for how the number 10 was chosen) --
that state design has since been replaced by region_57, so this script is
now a general sensitivity diagnostic rather than something a live config
value depends on.

Also covers two related questions, both using a deterministic (forced-LOS,
no shadow fading) virtual-grid probe against all 21 real sector positions,
so neighbor interference is real, only the noise is removed for a clean signal:
own-tilt effect on coverage by region (does downtilting sector 0 gain/lose
coverage in its own near/mid/far regions the way geometry predicts), and
neighbor-tilt effect (how much does sector 0's far-region coverage move from
its own tilt vs. its two REAL geometric neighbors' tilts).

Run: python scripts/tests/phase2_tilt_sensitivity.py

Saves to results/tests/phase2_tilt_sensitivity/:
  flip_rate_summary.png   -- per-sector count of grid cells clearing each
                             flip-rate bar (any / >=20% / >=50% / >=95%).
  rsrp_sinr_vs_distance_tilt.png -- RSRP vs. distance, SINR vs. tilt, sanity.
  own_tilt_by_region.png  -- net gained/lost coverage by near/mid/far region
                             as sector 0's own tilt sweeps, neighbors fixed.
  neighbor_tilt_factorial.png -- coverage vs. distance for sector 0's own
                             tilt, paneled by its two real neighbors' tilts.
"""

import os
import sys

import numpy as np
import sionna
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from helpers.utils import load_config
from helpers.simulation_engine import SimulationEngine

# ----------------------------- adjustable constants -------------------------
N_REALIZATIONS = 20          # independent shadow-fading draws per grid point
BASELINE_OTHER_TILT_DEG = 0  # every OTHER sector held at this tilt throughout
FLIP_RATE_THRESHOLDS = [0.0, 0.2, 0.5, 0.95]  # "any" / "sometimes" / "often" / "reliably"

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "tests", "phase2_tilt_sensitivity")
os.makedirs(OUT_DIR, exist_ok=True)

sionna.phy.config.precision = "single"
sionna.phy.config.device = "cuda:0" if torch.cuda.is_available() else "cpu"


def evaluate_flip_rates(engine: SimulationEngine) -> np.ndarray:
    """[num_bs, num_grid_cells] flip rate -- fraction of N_REALIZATIONS
    independent shadow-fading draws in which the coverage outcome at that
    grid cell differs somewhere across engine.downtilt_sweep_deg, sweeping
    ONLY that cell's own sector while every other sector stays at
    BASELINE_OTHER_TILT_DEG.
    """
    dtype, device = engine.topology.bs_loc.dtype, engine.topology.bs_loc.device
    baseline_tilt = np.full(engine.num_bs, BASELINE_OTHER_TILT_DEG, dtype=float)
    for etilt, t in zip(engine.kpi_manager.sector_etilts, baseline_tilt):
        etilt.set_tilt(t)

    def draw_outcomes(points_xy: np.ndarray, sector_i: int) -> np.ndarray:
        """[num_tilts, n_points] covered/not, one fresh channel draw."""
        n = points_xy.shape[0]
        z = torch.full((n, 1), engine.ut_height, dtype=dtype, device=device)
        xy = torch.as_tensor(points_xy, dtype=dtype, device=device)
        ut_loc = torch.cat([xy, z], dim=-1).unsqueeze(0)
        ut_orient = torch.zeros(1, n, 3, dtype=dtype, device=device)
        ut_vel = torch.zeros_like(ut_orient)
        in_state = torch.zeros(1, n, dtype=torch.bool, device=device)
        bs_virtual = engine.topology.mirror_bs_loc(ut_loc)
        engine.channel_model.set_topology(ut_loc, engine.topology.bs_loc[:1], ut_orient,
                                          engine.topology.bs_orientations[:1], ut_vel,
                                          in_state, None, bs_virtual)
        state = engine.large_scale_channel.generate_state()
        outcomes = []
        for t in engine.downtilt_sweep_deg:
            engine.kpi_manager.sector_etilts[sector_i].set_tilt(t)
            power = engine.kpi_manager.compute_tilt_sector_ue_rx_power(state)
            kpis = engine.kpi_manager.compute_ue_kpis(power, threshold_db=engine.coverage_threshold_db)
            outcomes.append(kpis["sinr_db"][0] > engine.coverage_threshold_db)
        engine.kpi_manager.sector_etilts[sector_i].set_tilt(baseline_tilt[sector_i])
        return np.stack(outcomes, axis=0)

    flip_rates = np.zeros((engine.num_bs, engine.num_grid_cells))
    for i in range(engine.num_bs):
        flip_counts = np.zeros(engine.num_grid_cells)
        for _ in range(N_REALIZATIONS):
            outcomes = draw_outcomes(engine.grid_points[i], i)
            flip_counts += ~np.all(outcomes == outcomes[0:1], axis=0)
        flip_rates[i] = flip_counts / N_REALIZATIONS
    return flip_rates


REFERENCE_TILT_DEG = 9.0  # sweep midpoint; also the "baseline" tilt for net gained/lost


def build_grid_state(engine: SimulationEngine, sector_i: int):
    """Deterministic (forced-LOS, no shadow fading) LargeScaleState for all 21
    real sector positions, evaluated at sector_i's virtual UE grid -- a clean,
    noise-free coverage probe with real neighbor interference.
    """
    dtype, device = engine.topology.bs_loc.dtype, engine.topology.bs_loc.device
    xy = engine.grid_points[sector_i]
    n = xy.shape[0]
    z = torch.full((n, 1), engine.ut_height, dtype=dtype, device=device)
    ut_loc = torch.cat([torch.as_tensor(xy, dtype=dtype, device=device), z], dim=-1).unsqueeze(0)
    ut_orient = torch.zeros(1, n, 3, dtype=dtype, device=device)
    ut_vel = torch.zeros_like(ut_orient)
    in_state = torch.zeros(1, n, dtype=torch.bool, device=device)  # all outdoor
    bs_virtual = engine.topology.mirror_bs_loc(ut_loc)
    engine.channel_model.set_topology(ut_loc, engine.topology.bs_loc, ut_orient,
                                      engine.topology.bs_orientations, ut_vel,
                                      in_state, True, bs_virtual)  # True: forced LOS
    return engine.large_scale_channel.generate_state()


def plot_rsrp_sinr_vs_distance_tilt(engine: SimulationEngine) -> None:
    """RSRP vs. distance-from-site, SINR vs. tilt, for sector 0's virtual grid."""
    state = build_grid_state(engine, 0)
    xy = engine.grid_points[0]
    bs_xy, _, _ = engine.topology.sector_basis(0)
    dist = np.linalg.norm(xy - bs_xy[None, :], axis=-1)

    baseline_tilt = np.full(engine.num_bs, REFERENCE_TILT_DEG)
    power = engine.kpi_manager.resolve_power_at_tilt(state, baseline_tilt)
    kpis = engine.kpi_manager.compute_ue_kpis(power)
    rsrp_dbm = kpis["rsrp_dbm"][0]

    sinr_by_tilt = []
    for t in engine.downtilt_sweep_deg:
        tilt_vec = baseline_tilt.copy()
        tilt_vec[0] = t
        power_t = engine.kpi_manager.resolve_power_at_tilt(state, tilt_vec)
        sinr_by_tilt.append(engine.kpi_manager.compute_ue_kpis(power_t)["sinr_db"][0].mean())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(dist, rsrp_dbm, s=4, alpha=0.4)
    axes[0].set_xlabel("Distance from site [m]")
    axes[0].set_ylabel("RSRP [dBm]")
    axes[0].set_title(f"RSRP vs. distance (all sectors at {REFERENCE_TILT_DEG:g} deg)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(engine.downtilt_sweep_deg, sinr_by_tilt, marker="o")
    axes[1].set_xlabel("Sector 0 downtilt [deg]")
    axes[1].set_ylabel("Mean SINR [dB] across sector 0's grid")
    axes[1].set_title("SINR vs. own tilt (neighbors fixed)")
    axes[1].grid(True, alpha=0.3)
    path = os.path.join(OUT_DIR, "rsrp_sinr_vs_distance_tilt.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_own_tilt_by_region(engine: SimulationEngine) -> None:
    """Net gained/lost coverage by near/mid/far region as sector 0's own tilt
    sweeps, every other sector held at REFERENCE_TILT_DEG.
    """
    state = build_grid_state(engine, 0)
    xy = engine.grid_points[0]
    membership = engine.topology.hotspot_region_membership(0, xy)
    baseline_tilt = np.full(engine.num_bs, REFERENCE_TILT_DEG)

    def covered_at(tilt_deg: float) -> np.ndarray:
        tilt_vec = baseline_tilt.copy()
        tilt_vec[0] = tilt_deg
        power = engine.kpi_manager.resolve_power_at_tilt(state, tilt_vec)
        kpis = engine.kpi_manager.compute_ue_kpis(power, threshold_db=engine.coverage_threshold_db)
        return kpis["sinr_db"][0] > engine.coverage_threshold_db

    baseline_covered = covered_at(REFERENCE_TILT_DEG)
    region_names = ["near", "mid", "far"]
    net = {r: [] for r in region_names}
    for t in engine.downtilt_sweep_deg:
        covered = covered_at(t)
        delta = covered.astype(int) - baseline_covered.astype(int)
        for r in region_names:
            net[r].append(int(delta[membership[r]].sum()))

    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / len(region_names)
    x = np.arange(len(engine.downtilt_sweep_deg))
    for k, r in enumerate(region_names):
        ax.bar(x + k * width, net[r], width=width, label=r)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x + width)
    ax.set_xticklabels([f"{t:g}" for t in engine.downtilt_sweep_deg])
    ax.set_xlabel("Sector 0 downtilt [deg]")
    ax.set_ylabel(f"Net gained(+)/lost(-) cells vs. {REFERENCE_TILT_DEG:g} deg baseline")
    ax.set_title("Own-tilt effect on coverage by region (neighbors fixed)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    path = os.path.join(OUT_DIR, "own_tilt_by_region.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    for r in region_names:
        print(f"  {r}: net gained/lost across sweep = {net[r]}")


def plot_neighbor_tilt_factorial(engine: SimulationEngine, sector_i: int = 0,
                                 probe_tilts_deg=(5.0, 9.0, 13.0)) -> None:
    """Coverage-vs-distance for sector_i's own tilt, paneled by its two real
    geometric neighbors' tilts -- a full own x neighbor1 x neighbor2 factorial.
    """
    neighbor_ids = engine.topology.neighbor_ids[sector_i]
    neighbors = [int(n) for n in neighbor_ids if n >= 0][:2]
    if len(neighbors) < 2:
        print(f"Sector {sector_i} has fewer than 2 real neighbors ({neighbors}); skipping factorial.")
        return
    n1, n2 = neighbors
    print(f"Sector {sector_i}'s real neighbors: {n1}, {n2}")

    state = build_grid_state(engine, sector_i)
    xy = engine.grid_points[sector_i]
    bs_xy, _, _ = engine.topology.sector_basis(sector_i)
    dist = np.linalg.norm(xy - bs_xy[None, :], axis=-1)
    dist_bins = np.linspace(0, dist.max(), 16)
    bin_centers = 0.5 * (dist_bins[:-1] + dist_bins[1:])
    bin_idx = np.clip(np.digitize(dist, dist_bins) - 1, 0, len(bin_centers) - 1)

    baseline_tilt = np.full(engine.num_bs, REFERENCE_TILT_DEG)
    far_mean_by_combo = {}  # (own, t1, t2) -> mean far-region coverage fraction
    membership = engine.topology.hotspot_region_membership(sector_i, xy)

    fig, axes = plt.subplots(len(probe_tilts_deg), len(probe_tilts_deg),
                             figsize=(4 * len(probe_tilts_deg), 3.5 * len(probe_tilts_deg)),
                             sharex=True, sharey=True)
    for i, t1 in enumerate(probe_tilts_deg):
        for j, t2 in enumerate(probe_tilts_deg):
            ax = axes[i, j]
            for own_t in probe_tilts_deg:
                tilt_vec = baseline_tilt.copy()
                tilt_vec[sector_i], tilt_vec[n1], tilt_vec[n2] = own_t, t1, t2
                power = engine.kpi_manager.resolve_power_at_tilt(state, tilt_vec)
                kpis = engine.kpi_manager.compute_ue_kpis(power, threshold_db=engine.coverage_threshold_db)
                covered = kpis["sinr_db"][0] > engine.coverage_threshold_db
                cov_by_bin = [covered[bin_idx == b].mean() if (bin_idx == b).any() else np.nan
                             for b in range(len(bin_centers))]
                ax.plot(bin_centers, cov_by_bin, label=f"own={own_t:g}", marker=".")
                far_mean_by_combo[(own_t, t1, t2)] = covered[membership["far"]].mean()
            ax.set_title(f"n{n1}={t1:g}, n{n2}={t2:g}", fontsize=9)
            if i == len(probe_tilts_deg) - 1:
                ax.set_xlabel("Distance [m]")
            if j == 0:
                ax.set_ylabel("Coverage fraction")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Sector {sector_i} coverage vs. distance -- own x neighbor({n1}) x neighbor({n2}) tilt factorial")
    path = os.path.join(OUT_DIR, "neighbor_tilt_factorial.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")

    # Decomposition: how much does far-region coverage move from each neighbor ALONE?
    far_vals = np.array([[[far_mean_by_combo[(o, t1, t2)] for t2 in probe_tilts_deg]
                         for t1 in probe_tilts_deg] for o in probe_tilts_deg])
    print(f"  Far-region coverage spread across all {far_vals.size} (own,n1,n2) combos: "
         f"{far_vals.min():.3f}-{far_vals.max():.3f}")
    for oi, own_t in enumerate(probe_tilts_deg):
        n1_alone = far_vals[oi].mean(axis=1)  # average over n2, vary n1
        n2_alone = far_vals[oi].mean(axis=0)  # average over n1, vary n2
        print(f"  own={own_t:g}: spread from n{n1} alone={n1_alone.max() - n1_alone.min():.3f}, "
             f"from n{n2} alone={n2_alone.max() - n2_alone.min():.3f}")


def main():
    cfg = load_config()
    torch.manual_seed(0)
    engine = SimulationEngine(cfg)

    print(f"scenario={cfg['topology']['scenario']}, {engine.num_bs} sectors, "
         f"{engine.grid_n}x{engine.grid_n}={engine.num_grid_cells} grid cells/sector, "
         f"candidate tilts={engine.downtilt_sweep_deg.tolist()} deg, "
         f"other sectors held at {BASELINE_OTHER_TILT_DEG} deg, N={N_REALIZATIONS} draws/cell")

    flip_rates = evaluate_flip_rates(engine)  # [num_bs, num_grid_cells]

    counts_per_threshold = {tau: (flip_rates >= tau if tau > 0 else flip_rates > 0).sum(axis=1)
                            for tau in FLIP_RATE_THRESHOLDS}
    for tau, counts in counts_per_threshold.items():
        label = "any flip" if tau == 0.0 else f">={tau:.0%} flip rate"
        print(f"cells/sector clearing '{label}': mean={counts.mean():.2f}, "
             f"median={np.median(counts):.1f}, max={counts.max()}")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sector_idx = np.arange(engine.num_bs)
    width = 0.8 / len(FLIP_RATE_THRESHOLDS)
    for k, (tau, counts) in enumerate(counts_per_threshold.items()):
        label = "any flip (>0%)" if tau == 0.0 else f">={tau:.0%} flip rate"
        ax.bar(sector_idx + k * width, counts, width=width, label=label)
    ax.set_xlabel("Sector index")
    ax.set_ylabel(f"Grid cells clearing threshold (out of {engine.num_grid_cells})")
    ax.set_title(f"Tilt-sensitive grid cells per sector\n"
                f"(N={N_REALIZATIONS} shadow-fading draws/cell, others held at {BASELINE_OTHER_TILT_DEG} deg)")
    ax.set_xticks(sector_idx)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    path = os.path.join(OUT_DIR, "flip_rate_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")

    plot_rsrp_sinr_vs_distance_tilt(engine)
    plot_own_tilt_by_region(engine)
    plot_neighbor_tilt_factorial(engine)


if __name__ == "__main__":
    main()
