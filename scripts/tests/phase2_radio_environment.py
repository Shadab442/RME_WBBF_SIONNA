"""Verification: the radio environment (RSRP/SINR/coverage) and how it
responds to tilt -- the sector's own tilt and its real geometric neighbors'.

Uses a deterministic (forced-LOS, no shadow fading) virtual-grid probe
against all 21 real sector positions, so neighbor interference is real,
only the noise is removed for a clean signal: RSRP vs. distance and SINR
vs. own tilt (sanity), the near/mid/far region cutoffs the rest of the
phases rely on, own-tilt effect on coverage by region (does downtilting
sector 0 gain/lose coverage in its own near/mid/far regions the way
geometry predicts), spatial RSRP/SINR/coverage heatmaps across the own-tilt
sweep, and neighbor-tilt effect (how much does sector 0's far-region
coverage move from its own tilt vs. its two REAL geometric neighbors' tilts).

Run: python scripts/tests/phase2_radio_environment.py

Saves to results/tests/phase2_radio_environment/:
  rsrp_sinr_vs_distance_tilt.png -- RSRP vs. distance, SINR vs. tilt, sanity.
  region_determination.png -- sector 0's grid, radial distance from site next
                             to the near/mid/far classification it implies.
  own_tilt_by_region.png  -- net gained/lost coverage by near/mid/far region
                             as sector 0's own tilt sweeps, neighbors fixed.
  neighbor_tilt_factorial.png -- coverage vs. distance for sector 0's own
                             tilt, paneled by its two real neighbors' tilts.
  rsrp_heatmap.png, sinr_heatmap.png, coverage_heatmap.png -- sector 0's
                             spatial grid, one column per candidate own-tilt:
                             absolute value (top row) and delta vs.
                             REFERENCE_TILT_DEG (bottom row).

Also prints a robust SINR [dB] range (calibrate_sinr_range) for drl/interface.py's
fixed min-max state normalization -- see that function's docstring.
"""

import os
import sys

import numpy as np
import sionna
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from helpers.utils import load_config
from helpers.simulation_engine import SimulationEngine, _HOTSPOT_NEAR_DIST_M, _HOTSPOT_FAR_DIST_M

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "tests", "phase2_radio_environment")
os.makedirs(OUT_DIR, exist_ok=True)

sionna.phy.config.precision = "single"
sionna.phy.config.device = "cuda:0" if torch.cuda.is_available() else "cpu"

REFERENCE_TILT_DEG = 9.0  # sweep midpoint; also the "baseline" tilt for net gained/lost


def build_grid_state(engine: SimulationEngine, sector_i: int):
    """LargeScaleState for all 21 real sector positions, evaluated at
    sector_i's virtual UE grid, with real neighbor interference.

    Only LOS is forced deterministic -- shadow fading is NOT disabled and is
    redrawn fresh every call (confirmed: RSRP at the same points differs by
    up to ~16 dB across two calls). Callers that want the underlying
    systematic trend rather than one noisy realization must average over
    multiple calls themselves (see plot_region_determination).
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


REGION_DETERMINATION_N_DRAWS = 15  # independent shadow-fading realizations to average over


def plot_region_determination(engine: SimulationEngine) -> None:
    """Sector 0's grid: radial distance from site, the explicit distance ->
    region threshold RULE that derives near/mid/far from it, the resulting
    spatial classification, and -- the actual justification for using
    distance at all -- RSRP/SINR vs. distance and per-region summaries,
    showing the cutoffs land where RSRP/SINR actually separate, not at an
    arbitrary geometric choice.

    Panels 4-6 average RSRP/SINR over REGION_DETERMINATION_N_DRAWS independent
    shadow-fading realizations per grid point (build_grid_state does NOT
    disable shadow fading -- a single draw's RSRP at a fixed point varies by
    up to ~16 dB run to run, which would otherwise swamp the real
    distance-dependent trend this plot exists to show).
    """
    xy = engine.grid_points[0]
    bs_xy, _, _ = engine.topology.sector_basis(0)
    dist = np.linalg.norm(xy - bs_xy[None, :], axis=-1)
    membership = engine.topology.hotspot_region_membership(0, xy)

    baseline_tilt = np.full(engine.num_bs, REFERENCE_TILT_DEG)
    rsrp_draws, sinr_draws = [], []
    for _ in range(REGION_DETERMINATION_N_DRAWS):
        state = build_grid_state(engine, 0)
        power = engine.kpi_manager.resolve_power_at_tilt(state, baseline_tilt)
        kpis = engine.kpi_manager.compute_ue_kpis(power)
        rsrp_draws.append(kpis["rsrp_dbm"][0])
        sinr_draws.append(kpis["sinr_db"][0])
    rsrp_dbm = np.mean(rsrp_draws, axis=0)
    sinr_db = np.mean(sinr_draws, axis=0)

    region_colors = {"near": "tab:red", "mid": "tab:orange", "far": "tab:blue"}
    region_labels = {
        "near": f"near (<{_HOTSPOT_NEAR_DIST_M:g} m)",
        "mid": f"mid ({_HOTSPOT_NEAR_DIST_M:g}-{_HOTSPOT_FAR_DIST_M:g} m)",
        "far": f"far (>={_HOTSPOT_FAR_DIST_M:g} m)",
    }
    region_order = ["near", "mid", "far"]

    fig, axes = plt.subplots(2, 3, figsize=(17, 11))

    sc = axes[0, 0].scatter(xy[:, 0], xy[:, 1], c=dist, cmap="viridis", s=8)
    axes[0, 0].scatter(*bs_xy, c="red", marker="*", s=150, zorder=5)
    fig.colorbar(sc, ax=axes[0, 0], label="Distance from site [m]")
    axes[0, 0].set_title("1. Radial distance from site")
    axes[0, 0].set_xlabel("x [m]")
    axes[0, 0].set_ylabel("y [m]")
    axes[0, 0].set_aspect("equal")
    axes[0, 0].grid(True, alpha=0.3)

    # The rule itself: every grid cell's own distance plotted against its
    # resulting region, with the two threshold distances drawn as vertical
    # lines -- this is what actually produces panel 3, not just a legend for it.
    region_y = {"near": 0, "mid": 1, "far": 2}
    for region, color in region_colors.items():
        mask = membership[region]
        if mask.any():
            jitter = (np.random.default_rng(0).random(mask.sum()) - 0.5) * 0.6
            axes[0, 1].scatter(dist[mask], region_y[region] + jitter, c=color, s=6, alpha=0.5)
    axes[0, 1].axvline(_HOTSPOT_NEAR_DIST_M, color="black", linestyle="--", linewidth=1)
    axes[0, 1].axvline(_HOTSPOT_FAR_DIST_M, color="black", linestyle="--", linewidth=1)
    axes[0, 1].text(_HOTSPOT_NEAR_DIST_M, 2.55, f"{_HOTSPOT_NEAR_DIST_M:g} m", ha="center", fontsize=8)
    axes[0, 1].text(_HOTSPOT_FAR_DIST_M, 2.55, f"{_HOTSPOT_FAR_DIST_M:g} m", ha="center", fontsize=8)
    axes[0, 1].set_yticks([0, 1, 2])
    axes[0, 1].set_yticklabels(["near", "mid", "far"])
    axes[0, 1].set_ylim(-0.6, 2.9)
    axes[0, 1].set_xlabel("Distance from site [m]")
    axes[0, 1].set_title("2. The threshold rule: distance -> region")
    axes[0, 1].grid(True, axis="x", alpha=0.3)

    for region, color in region_colors.items():
        mask = membership[region]
        if mask.any():
            axes[0, 2].scatter(xy[mask, 0], xy[mask, 1], c=color, s=8, label=region_labels[region])
    axes[0, 2].scatter(*bs_xy, c="black", marker="*", s=150, zorder=5)
    axes[0, 2].set_title("3. Resulting spatial classification")
    axes[0, 2].legend(fontsize=8)
    axes[0, 2].set_xlabel("x [m]")
    axes[0, 2].set_ylabel("y [m]")
    axes[0, 2].set_aspect("equal")
    axes[0, 2].grid(True, alpha=0.3)

    # 4/5. Why distance at all: RSRP and SINR vs. distance, colored by the same
    # region each point was assigned, cutoffs overlaid -- the justification is
    # that RSRP/SINR actually separate near these distances, not just that we
    # drew lines on a map.
    for metric_vals, ax, ylabel, panel_num in [
        (rsrp_dbm, axes[1, 0], "RSRP [dBm]", "4"), (sinr_db, axes[1, 1], "SINR [dB]", "5"),
    ]:
        for region, color in region_colors.items():
            mask = membership[region]
            if mask.any():
                ax.scatter(dist[mask], metric_vals[mask], c=color, s=6, alpha=0.5, label=region_labels[region])
        ax.axvline(_HOTSPOT_NEAR_DIST_M, color="black", linestyle="--", linewidth=1)
        ax.axvline(_HOTSPOT_FAR_DIST_M, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Distance from site [m]")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{panel_num}. Mean {ylabel.split(' ')[0]} vs. distance "
                    f"({REGION_DETERMINATION_N_DRAWS} draws, all sectors at {REFERENCE_TILT_DEG:g} deg)")
        ax.grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=7)

    # 6. Per-region summary: mean +/- std RSRP and SINR, so the separation is a
    # number, not just visual overlap-by-eye in panels 4/5.
    ax = axes[1, 2]
    rsrp_mean = [rsrp_dbm[membership[r]].mean() for r in region_order]
    rsrp_std = [rsrp_dbm[membership[r]].std() for r in region_order]
    sinr_mean = [sinr_db[membership[r]].mean() for r in region_order]
    sinr_std = [sinr_db[membership[r]].std() for r in region_order]
    x = np.arange(3)
    ax2 = ax.twinx()
    b1 = ax.bar(x - 0.18, rsrp_mean, yerr=rsrp_std, width=0.32, color="tab:blue",
               capsize=4, label="RSRP [dBm]")
    b2 = ax2.bar(x + 0.18, sinr_mean, yerr=sinr_std, width=0.32, color="tab:green",
                capsize=4, label="SINR [dB]")
    ax.set_xticks(x)
    ax.set_xticklabels(region_order)
    ax.set_ylabel("Mean RSRP [dBm]", color="tab:blue")
    ax2.set_ylabel("Mean SINR [dB]", color="tab:green")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:green")
    ax.set_title("6. Per-region mean +/- std across cells\n(fading-averaged; std is real spatial spread)")
    ax.legend(handles=[b1, b2], fontsize=8, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Sector 0: why radial distance determines the near/mid/far regions "
                f"({REGION_DETERMINATION_N_DRAWS}-draw shadow-fading average, all sectors at "
                f"{REFERENCE_TILT_DEG:g} deg)")
    path = os.path.join(OUT_DIR, "region_determination.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    for i, r in enumerate(region_order):
        print(f"  {r}: RSRP={rsrp_mean[i]:.1f}+/-{rsrp_std[i]:.1f} dBm, "
             f"SINR={sinr_mean[i]:.1f}+/-{sinr_std[i]:.1f} dB")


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


def plot_spatial_heatmaps(engine: SimulationEngine) -> None:
    """RSRP/SINR/coverage spatial heatmaps for sector 0's grid: one figure per
    metric, top row the absolute value at each candidate own-tilt, bottom row
    the delta vs. REFERENCE_TILT_DEG (neighbors fixed throughout).
    """
    state = build_grid_state(engine, 0)
    xy = engine.grid_points[0]
    bs_xy, _, _ = engine.topology.sector_basis(0)
    baseline_tilt = np.full(engine.num_bs, REFERENCE_TILT_DEG)
    tilts = engine.downtilt_sweep_deg

    def metrics_at(tilt_deg: float) -> tuple:
        tilt_vec = baseline_tilt.copy()
        tilt_vec[0] = tilt_deg
        power = engine.kpi_manager.resolve_power_at_tilt(state, tilt_vec)
        kpis = engine.kpi_manager.compute_ue_kpis(power, threshold_db=engine.coverage_threshold_db)
        rsrp, sinr = kpis["rsrp_dbm"][0], kpis["sinr_db"][0]
        covered = (sinr > engine.coverage_threshold_db).astype(float)
        return rsrp, sinr, covered

    ref_rsrp, ref_sinr, ref_covered = metrics_at(REFERENCE_TILT_DEG)
    abs_vals = {"rsrp": [], "sinr": [], "coverage": []}
    diff_vals = {"rsrp": [], "sinr": [], "coverage": []}
    for t in tilts:
        rsrp, sinr, covered = metrics_at(t)
        abs_vals["rsrp"].append(rsrp); diff_vals["rsrp"].append(rsrp - ref_rsrp)
        abs_vals["sinr"].append(sinr); diff_vals["sinr"].append(sinr - ref_sinr)
        abs_vals["coverage"].append(covered); diff_vals["coverage"].append(covered - ref_covered)

    metric_specs = [("rsrp", "RSRP [dBm]"), ("sinr", "SINR [dB]"), ("coverage", "Coverage (1=covered)")]
    for key, label in metric_specs:
        abs_arr = np.array(abs_vals[key])
        diff_arr = np.array(diff_vals[key])
        abs_vmin, abs_vmax = abs_arr.min(), abs_arr.max()
        diff_absmax = max(np.abs(diff_arr).max(), 1e-6)

        fig, axes = plt.subplots(2, len(tilts), figsize=(2.6 * len(tilts), 5.8), sharex=True, sharey=True)
        for i, t in enumerate(tilts):
            sc = axes[0, i].scatter(xy[:, 0], xy[:, 1], c=abs_arr[i], cmap="viridis",
                                    s=6, vmin=abs_vmin, vmax=abs_vmax)
            axes[0, i].scatter(*bs_xy, c="red", marker="*", s=50, zorder=5)
            axes[0, i].set_title(f"{t:g} deg", fontsize=9)

            sc2 = axes[1, i].scatter(xy[:, 0], xy[:, 1], c=diff_arr[i], cmap="RdBu_r",
                                     s=6, vmin=-diff_absmax, vmax=diff_absmax)
            axes[1, i].scatter(*bs_xy, c="black", marker="*", s=50, zorder=5)
        for ax in axes.flat:
            ax.set_aspect("equal")
        fig.colorbar(sc, ax=axes[0, :].tolist(), label=label, shrink=0.8)
        fig.colorbar(sc2, ax=axes[1, :].tolist(), label=f"Delta vs {REFERENCE_TILT_DEG:g} deg", shrink=0.8)
        axes[0, 0].set_ylabel("Absolute")
        axes[1, 0].set_ylabel("Delta")
        fig.suptitle(f"Sector 0 spatial {label} by own tilt (neighbors fixed at "
                    f"{REFERENCE_TILT_DEG:g} deg)")
        path = os.path.join(OUT_DIR, f"{key}_heatmap.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")


SINR_CALIBRATION_N_DRAWS = 10  # independent shadow-fading realizations to average over
SINR_CALIBRATION_PERCENTILES = (1, 99)  # robust to shadow-fading outliers vs. true min/max


def calibrate_sinr_range(engine: SimulationEngine) -> tuple:
    """Print a robust SINR [dB] range for drl/interface.py's fixed min-max normalization.

    Pools SINR across sector 0's full grid, the whole own-tilt sweep (neighbors
    fixed at REFERENCE_TILT_DEG, same condition as plot_spatial_heatmaps), and
    SINR_CALIBRATION_N_DRAWS independent shadow-fading realizations, then reports
    SINR_CALIBRATION_PERCENTILES instead of true min/max -- a single draw's SINR
    at a fixed point swings widely from shadow fading alone (see build_grid_state),
    so true min/max would be outlier-sensitive.
    """
    xy = engine.grid_points[0]
    baseline_tilt = np.full(engine.num_bs, REFERENCE_TILT_DEG)
    pooled = []
    for _ in range(SINR_CALIBRATION_N_DRAWS):
        state = build_grid_state(engine, 0)
        for t in engine.downtilt_sweep_deg:
            tilt_vec = baseline_tilt.copy()
            tilt_vec[0] = t
            power = engine.kpi_manager.resolve_power_at_tilt(state, tilt_vec)
            pooled.append(engine.kpi_manager.compute_ue_kpis(power)["sinr_db"][0])
    pooled = np.concatenate(pooled)
    lo, hi = np.percentile(pooled, SINR_CALIBRATION_PERCENTILES)
    true_min, true_max = pooled.min(), pooled.max()
    print(f"SINR calibration: pooled {pooled.size} samples over {SINR_CALIBRATION_N_DRAWS} draws x "
         f"{len(engine.downtilt_sweep_deg)} tilts x {xy.shape[0]} grid points")
    print(f"  true min/max = {true_min:.2f}/{true_max:.2f} dB")
    print(f"  p{SINR_CALIBRATION_PERCENTILES[0]}/p{SINR_CALIBRATION_PERCENTILES[1]} = {lo:.2f}/{hi:.2f} dB "
         "-- copy into drl/interface.py as _SINR_MIN_DB/_SINR_MAX_DB")
    return float(lo), float(hi)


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
         f"candidate tilts={engine.downtilt_sweep_deg.tolist()} deg")

    plot_rsrp_sinr_vs_distance_tilt(engine)
    plot_region_determination(engine)
    plot_own_tilt_by_region(engine)
    plot_spatial_heatmaps(engine)
    calibrate_sinr_range(engine)
    plot_neighbor_tilt_factorial(engine)


if __name__ == "__main__":
    main()
