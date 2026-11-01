"""Verification: UE placement (helpers/ue_drop.py), cluster mobility
(helpers/mobility.py), and LOS persistence in response to mobility
(helpers/channel_state.py's LosStatePersistence).

Builds a real SimulationEngine and steps it like a normal run, reading
positions/cluster state directly off engine.mobility rather than any
separate probe -- this is exactly what a real run does, just observed.

Run: python scripts/tests/phase3_ue_mobility.py

Saves to results/tests/phase3_ue_mobility/:
  1. ue_placement.png       -- sector-0 UE scatter at interval 0, colored by
                                near/mid/far region, marker by indoor/outdoor.
  2. cluster_hold_jump.png  -- cluster reference points across several
                                intervals, showing hold vs. jump transitions.
  3. los_persistence.png    -- LOS state over time for a handful of UEs,
                                persistence on vs. off, side by side.
"""

import copy
import os
import sys

import numpy as np
import sionna
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from helpers.utils import load_config
from helpers.simulation_engine import SimulationEngine

NUM_INTERVALS = 25
NUM_TRACKED_UES = 20
REGION_COLORS = {"near": "tab:red", "mid": "tab:orange", "far": "tab:blue"}

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "tests", "phase3_ue_mobility")
os.makedirs(OUT_DIR, exist_ok=True)

sionna.phy.config.precision = "single"
sionna.phy.config.device = "cuda:0" if torch.cuda.is_available() else "cpu"


def build_engine(los_persistence_enabled: bool = None, stochastic_los: bool = False) -> SimulationEngine:
    cfg = load_config()
    if los_persistence_enabled is not None:
        cfg["channel"]["los_state_persistence_enabled"] = los_persistence_enabled
    if stochastic_los:
        # force_los=true (the committed default) makes every link LOS unconditionally --
        # LOS persistence has nothing to hold in that case. Only meaningful to demonstrate
        # under 3GPP's stochastic per-link LOS/NLOS draw (force_los=null).
        cfg["channel"]["force_los"] = None
    torch.manual_seed(0)
    return SimulationEngine(cfg)


def plot_ue_placement(engine: SimulationEngine) -> None:
    """Sector-0 UE scatter at the current positions, colored by region."""
    ut_loc = engine.mobility.ut_loc.detach().cpu().numpy()
    sector_idx, cell_idx = engine.topology.assign_to_sector_rhombus_grid(ut_loc[:, :2])
    own = sector_idx == 0
    xy = ut_loc[own, :2]
    membership = engine.topology.hotspot_region_membership(0, xy)
    indoor = engine.in_state.detach().cpu().numpy().reshape(-1)[own]

    fig, ax = plt.subplots(figsize=(7, 7))
    for region, color in REGION_COLORS.items():
        mask = membership[region]
        for is_indoor, marker, alpha, label_suffix in [(False, "o", 0.8, "outdoor"), (True, "^", 0.8, "indoor")]:
            m = mask & (indoor == is_indoor)
            if m.any():
                ax.scatter(xy[m, 0], xy[m, 1], c=color, marker=marker, alpha=alpha, s=25,
                          label=f"{region} ({label_suffix})")
    bs_xy, _, _ = engine.topology.sector_basis(0)
    ax.scatter(*bs_xy, c="black", marker="*", s=200, label="site", zorder=5)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Sector 0 UE placement at interval 0\n(color=region, marker=indoor/outdoor)")
    ax.legend(fontsize=7, ncol=2, loc="best")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    path = os.path.join(OUT_DIR, "ue_placement.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}  (sector 0: {own.sum()} UEs, "
         f"near={membership['near'].sum()} mid={membership['mid'].sum()} far={membership['far'].sum()})")


def plot_cluster_hold_jump(engine: SimulationEngine) -> None:
    """Cluster reference points across several intervals -- hold vs. jump."""
    cluster_sector = engine.mobility.cluster_sector
    own_clusters = cluster_sector == 0
    type_names = ["near", "mid", "far"]  # cluster_type holds these strings directly

    snapshots, jump_flags = [], []
    panel_intervals = sorted(set(np.linspace(0, NUM_INTERVALS - 1, 6).astype(int).tolist()))
    for interval in range(NUM_INTERVALS):
        if interval in panel_intervals:
            ref_xy = engine.mobility.ref_xy.detach().cpu().numpy()[own_clusters]
            cluster_type = engine.mobility.cluster_type[own_clusters]
            snapshots.append((interval, ref_xy.copy(), cluster_type.copy()))
        engine.step_environment(interval == NUM_INTERVALS - 1)
        jump_flags.append(bool(engine.mobility.transitioned_this_step))

    fig, axes = plt.subplots(1, len(snapshots), figsize=(3.2 * len(snapshots), 3.6), sharex=True, sharey=True)
    bs_xy, _, _ = engine.topology.sector_basis(0)
    for ax, (interval, ref_xy, cluster_type) in zip(axes, snapshots):
        for name in type_names:
            m = cluster_type == name
            if m.any():
                ax.scatter(ref_xy[m, 0], ref_xy[m, 1], c=REGION_COLORS[name], s=30, label=name)
        ax.scatter(*bs_xy, c="black", marker="*", s=100, zorder=5)
        jumped = "jump" if jump_flags[interval] else "hold"
        ax.set_title(f"t={interval} ({jumped})", fontsize=9)
        ax.set_aspect("equal")
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle("Sector 0 cluster reference points over time -- hold vs. jump")
    path = os.path.join(OUT_DIR, "cluster_hold_jump.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}  (jump intervals: {[i for i, j in enumerate(jump_flags) if j]})")


def track_los(engine: SimulationEngine) -> tuple:
    """Track a handful of sector-0 UEs' LOS state and their cluster's jump intervals.

    :output: (los_over_time [NUM_TRACKED_UES, NUM_INTERVALS] bool,
        jump_intervals [NUM_INTERVALS] bool -- any tracked UE's cluster jumped).
    """
    ut_loc0 = engine.mobility.ut_loc.detach().cpu().numpy()
    sector_idx, _ = engine.topology.assign_to_sector_rhombus_grid(ut_loc0[:, :2])
    own = np.where(sector_idx == 0)[0]
    # Farthest-from-site UEs: 3GPP's distance-dependent LOS probability makes NLOS far more
    # likely out there, so this is where persistence actually has something to hold.
    bs_xy, _, _ = engine.topology.sector_basis(0)
    dist = np.linalg.norm(ut_loc0[own, :2] - bs_xy[None, :], axis=-1)
    tracked_ue = own[np.argsort(dist)[::-1][:NUM_TRACKED_UES]]

    los_over_time = np.zeros((len(tracked_ue), NUM_INTERVALS), dtype=bool)
    jump_intervals = np.zeros(NUM_INTERVALS, dtype=bool)
    for interval in range(NUM_INTERVALS):
        engine.step_environment(interval == NUM_INTERVALS - 1)
        los = engine.channel_model._scenario._los.detach().cpu().numpy()  # [1, num_bs, num_ut]
        los_over_time[:, interval] = los[0, 0, tracked_ue]
        jump_intervals[interval] = bool(engine.mobility.transitioned_this_step)
    return los_over_time, jump_intervals


def plot_los_persistence() -> None:
    """LOS state over time for persistence on vs. off, side by side."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, enabled in zip(axes, [True, False]):
        engine = build_engine(los_persistence_enabled=enabled, stochastic_los=True)
        los_over_time, jump_intervals = track_los(engine)
        for i, row in enumerate(los_over_time):
            ax.step(range(NUM_INTERVALS), row.astype(int) + i * 1.3, where="post", linewidth=1.5)
        for t in np.where(jump_intervals)[0]:
            ax.axvline(t, color="gray", alpha=0.4, linestyle="--")
        ax.set_ylabel("UE index (offset)")
        ax.set_title(f"los_state_persistence_enabled={enabled}  "
                    f"(dashed lines = a tracked UE's cluster jumped)")
        ax.set_yticks([])
    axes[-1].set_xlabel("Tilt control interval")
    fig.suptitle("LOS state over time, per UE (1=LOS, 0=NLOS, offset per UE for readability)")
    path = os.path.join(OUT_DIR, "los_persistence.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    engine = build_engine()
    print(f"scenario={engine.topology.scenario if hasattr(engine.topology, 'scenario') else 'uma'}, "
         f"{engine.num_bs} sectors, {engine.num_ut} UEs")
    plot_ue_placement(engine)

    engine = build_engine()
    plot_cluster_hold_jump(engine)

    plot_los_persistence()


if __name__ == "__main__":
    main()
