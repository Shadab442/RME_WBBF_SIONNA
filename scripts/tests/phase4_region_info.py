"""Verification: helpers/region_info_provider.py -- RegionInfoProvider (any
granularity), CoverageRewardTracker, and bayesian_region_weights (the
radio-map inference step for non-anchor UEs).

Run: python scripts/tests/phase4_region_info.py

Saves to results/tests/phase4_region_info/:
  region_maps.png             -- near/mid/far and tile partitions
                                  for sector 0, side by side.
  anchor_sampling_accuracy.png -- RegionInfoProvider's anchor-gated occupancy
                                  estimate vs. ground truth under 3 real
                                  anchor-sparsity stress conditions (uniform
                                  minimal, crowded-region blackout, heavy indoor).
  radio_map_accuracy.png      -- bayesian_region_weights overall and
                                  per-sector accuracy.
The synthetic correctness checks (RegionInfoProvider, CoverageRewardTracker)
print PASS/FAIL, no plot.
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
from helpers.measurement.region_info_provider import (
    RegionInfoProvider, CoverageRewardTracker, bayesian_region_weights,
    build_near_mid_far_map, build_tile_map,
)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "tests", "phase4_region_info")
os.makedirs(OUT_DIR, exist_ok=True)

sionna.phy.config.precision = "single"
sionna.phy.config.device = "cuda:0" if torch.cuda.is_available() else "cpu"


def check(name: str, got, expected, tol: float = 1e-6) -> bool:
    ok = np.allclose(got, expected, atol=tol)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got}, expected={expected}")
    return ok


# ----------------------------- Part 1: spatial maps --------------------------
def plot_region_maps(engine: SimulationEngine) -> None:
    near_mid_far_map, nmf_names = build_near_mid_far_map(engine._hotspot_near_mask, engine._hotspot_mid_mask)
    tile_map, tile_names = build_tile_map(engine.topology, engine.grid_points, engine.num_bs)

    xy = engine.grid_points[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (title, region_idx, names) in zip(axes, [
        ("near/mid/far", near_mid_far_map, nmf_names),
        ("tile (fine-grid)", tile_map[0], tile_names),
    ]):
        valid = region_idx >= 0
        sc = ax.scatter(xy[valid, 0], xy[valid, 1], c=region_idx[valid], cmap="tab20", s=8)
        ax.scatter(xy[~valid, 0], xy[~valid, 1], c="lightgray", s=8)
        ax.set_title(f"{title}\n({len(names)} regions)")
        ax.set_aspect("equal")
    fig.suptitle("Sector 0 location-to-region maps")
    path = os.path.join(OUT_DIR, "region_maps.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ------------------------ Part 2: RegionInfoProvider correctness -------------
def check_region_info_provider() -> bool:
    print("\nPart 2: RegionInfoProvider synthetic correctness")
    # 2 sectors, cells 0/2 -> region 0, cells 1/3 -> region 1.
    provider = RegionInfoProvider(num_bs=2, cell_to_region=np.array([0, 1, 0, 1]), region_names=("A", "B"))
    sector_idx = np.array([0, 0, 0, 1, 1])
    cell_idx = np.array([0, 1, 1, 2, 3])
    sinr_db = np.array([10.0, 20.0, 30.0, 5.0, 15.0])
    provider.accumulate(sector_idx, cell_idx, sinr_db)
    occupancy, _, sinr_p50, _ = provider.compute()

    ok = True
    ok &= check("sector0 region A occupancy (cell 0 -> 1 UE)", occupancy[0, 0], 1.0)
    ok &= check("sector0 region B occupancy (cell 1 -> 2 UEs)", occupancy[0, 1], 2.0)
    ok &= check("sector1 region A occupancy (cell 2 -> 1 UE)", occupancy[1, 0], 1.0)
    ok &= check("sector1 region B occupancy (cell 3 -> 1 UE)", occupancy[1, 1], 1.0)
    ok &= check("sector0 region B median SINR (20,30 -> 25)", sinr_p50[0, 1], 25.0)

    # Inclusion mask + region_idx_override.
    provider2 = RegionInfoProvider(num_bs=1, cell_to_region=np.array([0, 1]), region_names=("A", "B"))
    sector_idx = np.array([0, 0, 0])
    cell_idx = np.array([0, 0, 1])
    sinr_db = np.array([1.0, 2.0, 3.0])
    mask = np.array([True, False, True])  # drop the second UE
    provider2.accumulate(sector_idx, cell_idx, sinr_db, inclusion_mask=mask)
    occupancy2, _, _, _ = provider2.compute()
    ok &= check("inclusion_mask excludes dropped UE (region A occupancy)", occupancy2[0, 0], 1.0)

    provider3 = RegionInfoProvider(num_bs=1, cell_to_region=np.array([0, 1]), region_names=("A", "B"))
    override = np.array([1, 1, 0])  # force all three UEs to region B, B, A
    provider3.accumulate(sector_idx, cell_idx, sinr_db, region_idx_override=override)
    occupancy3, _, _, _ = provider3.compute()
    ok &= check("region_idx_override relabels regardless of cell_idx (region B occupancy)", occupancy3[0, 1], 2.0)
    return ok


# ------------------------ Part 3: CoverageRewardTracker ----------------------
def check_coverage_reward_tracker() -> bool:
    print("\nPart 3: CoverageRewardTracker synthetic correctness")
    tracker = CoverageRewardTracker(num_bs=2, num_ut=10)
    sector_idx = np.array([0, 0, 0, 1, 1])
    covered = np.array([True, True, False, True, False])
    tracker.accumulate(sector_idx, covered)
    closes = np.array([True, True])
    reward = tracker.compute(closes)
    ok = check("reward = covered(3)/num_ut(10)", reward, np.full(2, 0.3))

    # Controlled perturbation: cover 2 more UEs, confirm reward increases by exactly 2/num_ut.
    tracker2 = CoverageRewardTracker(num_bs=1, num_ut=10)
    tracker2.accumulate(np.zeros(5, dtype=int), np.array([True, True, False, False, False]))
    reward_before = tracker2.compute(np.array([True]))[0]
    tracker2.accumulate(np.zeros(5, dtype=int), np.array([True, True, True, True, False]))
    reward_after = tracker2.compute(np.array([True]))[0]
    ok &= check("reward delta matches 2 newly-covered UEs / num_ut", reward_after - reward_before, 2.0 / 10)
    return ok


# ------------------------ Part 4: anchor-sampling accuracy under stress ------
# Every region genuinely present in every condition (the committed config's pure
# near/mid/far splits can't stress-test anchor sparsity -- the dominant region
# always has enough UEs to survive dropout regardless), matching the old
# phase4_mixed_111.py/_mixed_zero_heavy.py/_outdoor_020.py convention.
MIXED_DEMAND_STATES = [[2, 6, 2], [6, 3, 1], [1, 3, 6]]


def _build_stressed_engine(condition: str) -> SimulationEngine:
    cfg = load_config()
    cfg["mobility"]["hotspot"]["demand_states"] = MIXED_DEMAND_STATES
    if condition == "uniform_minimal":
        # Balanced anchor selection at a low overall rate -- a thin, even spread.
        cfg["topology"]["anchor_selection_mode"] = "balanced"
        cfg["topology"]["outdoor_gnss_prob"] = 0.3
        cfg["topology"]["indoor_gnss_prob"] = 0.3
    elif condition == "heavy_indoor":
        # 80% indoor UEs; committed outdoor=anchor/indoor=not split does the rest.
        cfg["topology"]["outdoor_ue_ratio_override"] = 0.2
        cfg["topology"]["outdoor_gnss_prob"] = 1.0
        cfg["topology"]["indoor_gnss_prob"] = 0.0
    # "crowded_blackout" uses the committed anchor config; the blackout itself
    # is applied directly to location_reporting_mask after construction, below.
    torch.manual_seed(0)
    return SimulationEngine(cfg)


def check_anchor_sampling_accuracy() -> None:
    """RegionInfoProvider's anchor-gated occupancy estimate vs. ground truth,
    under three real anchor-sparsity stress conditions:
      uniform_minimal  -- balanced anchor selection, thin (~30%) overall rate.
      crowded_blackout -- the single most-populated region gets ZERO anchors
                          (worst case: the crowd is exactly where GNSS goes dark),
                          the other two keep a normal 20% anchor rate.
      heavy_indoor     -- 80% indoor UEs, only outdoor UEs anchor (committed rule).
    """
    print("\nPart 4: anchor-sampling accuracy under real anchor-sparsity stress conditions")
    conditions = ["uniform_minimal", "crowded_blackout", "heavy_indoor"]
    region_names = ["near", "mid", "far"]
    results = {}

    for condition in conditions:
        engine = _build_stressed_engine(condition)
        near_mid_far_map, names = build_near_mid_far_map(engine._hotspot_near_mask, engine._hotspot_mid_mask)
        state = engine.step_environment(False)
        ut_loc = engine.mobility.ut_loc.detach().cpu().numpy()
        sector_idx, cell_idx = engine.topology.assign_to_sector_rhombus_grid(ut_loc[:, :2])
        power_w = engine.kpi_manager.resolve_power_at_tilt(state, np.full(engine.num_bs, 9.0))[0]
        sinr_db = engine.kpi_manager.compute_ue_kpis(power_w[None, :, :])["sinr_db"][0]

        resolved = sector_idx >= 0
        region_idx_flat = near_mid_far_map[np.clip(cell_idx, 0, engine.num_grid_cells - 1)]

        if condition == "crowded_blackout":
            true_counts = np.array([((region_idx_flat == r) & resolved).sum() for r in range(3)])
            crowded_region = int(true_counts.argmax())
            rng = np.random.default_rng(0)
            keep = rng.random(engine.num_ut) < 0.2
            anchor_mask = (region_idx_flat != crowded_region) & keep & resolved
            print(f"  crowded_blackout: region '{region_names[crowded_region]}' "
                 f"({true_counts[crowded_region]} UEs, most populated) gets zero anchors")
        else:
            anchor_mask = engine.location_reporting_mask

        ground_truth = RegionInfoProvider(engine.num_bs, near_mid_far_map, names)
        ground_truth.accumulate(sector_idx, cell_idx, sinr_db)
        true_occupancy, _, _, _ = ground_truth.compute()
        true_per_region = true_occupancy.sum(axis=0)

        estimator = RegionInfoProvider(engine.num_bs, near_mid_far_map, names)
        estimator.accumulate(sector_idx, cell_idx, sinr_db, inclusion_mask=anchor_mask)
        anchor_occupancy, _, _, _ = estimator.compute()
        anchor_per_region = anchor_occupancy.sum(axis=0)

        anchor_frac_per_region = np.array([
            (anchor_mask & resolved & (region_idx_flat == r)).sum()
            / max(1, (resolved & (region_idx_flat == r)).sum())
            for r in range(3)
        ])
        scaled_estimate = np.where(anchor_frac_per_region > 0,
                                   anchor_per_region / np.maximum(anchor_frac_per_region, 1e-9), 0.0)
        results[condition] = (true_per_region, scaled_estimate, anchor_frac_per_region)

        for r, name in enumerate(region_names):
            print(f"    {name}: anchor_frac={anchor_frac_per_region[r]:.1%}, true={true_per_region[r]:.0f}, "
                 f"scaled_estimate={scaled_estimate[r]:.1f}")

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(region_names))
    width = 0.8 / len(conditions)
    for k, condition in enumerate(conditions):
        true_per_region, scaled_estimate, _ = results[condition]
        rel_error = np.abs(scaled_estimate - true_per_region) / np.maximum(true_per_region, 1)
        ax.bar(x + k * width, rel_error * 100, width=width, label=condition)
    ax.set_xticks(x + width)
    ax.set_xticklabels(region_names)
    ax.set_xlabel("Region")
    ax.set_ylabel("Relative error in scaled occupancy estimate [%]")
    ax.set_title("Anchor-sampling accuracy under stress (mixed demand, 3 real conditions)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    path = os.path.join(OUT_DIR, "anchor_sampling_accuracy.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ------------------------ Part 5: radio-map classification accuracy ---------
def check_radio_map_accuracy(num_intervals: int = 12) -> None:
    print("\nPart 5: radio-map non-anchor region-classification accuracy")
    cfg = load_config()
    cfg["algorithms"]["drl"]["non_anchor_region_handling"] = "radio_map"
    torch.manual_seed(0)
    engine = SimulationEngine(cfg)

    correct_total, count_total = 0, 0
    correct_per_sector = np.zeros(engine.num_bs)
    count_per_sector = np.zeros(engine.num_bs)
    for interval in range(num_intervals):
        state = engine.step_environment(interval == num_intervals - 1)
        ut_loc = engine.mobility.ut_loc.detach().cpu().numpy()
        sector_idx, cell_idx = engine.topology.assign_to_sector_rhombus_grid(ut_loc[:, :2])
        power_w = engine.kpi_manager.resolve_power_at_tilt(state, np.full(engine.num_bs, 9.0))[0]
        kpis = engine.kpi_manager.compute_ue_kpis(power_w[None, :, :])
        rsrp_db, sinr_db = kpis["rsrp_dbm"][0], kpis["sinr_db"][0]
        gt_rsrp_db, gt_sinr_db = engine.radio_map.evaluate(np.full(engine.num_bs, 9.0))

        # Geographic-cell truth, like the engine's own region_idx_true for geographic mode.
        true_region = engine.region_info.cell_to_region[0][np.clip(cell_idx, 0, engine.num_grid_cells - 1)]
        weights = bayesian_region_weights(
            sector_idx, rsrp_db, sinr_db, engine.location_reporting_mask, true_region,
            gt_rsrp_db, gt_sinr_db, engine.region_info.cell_to_region, engine.region_info.num_regions,
            engine.radio_map_kde_bandwidth_rsrp_db)
        guess = weights.argmax(axis=1)

        non_anchor = ~engine.location_reporting_mask
        resolved = (sector_idx >= 0) & non_anchor
        correct = guess[resolved] == true_region[resolved]
        correct_total += correct.sum()
        count_total += correct.size
        for s in np.unique(sector_idx[resolved]):
            m = resolved & (sector_idx == s)
            correct_per_sector[s] += (guess[m] == true_region[m]).sum()
            count_per_sector[s] += m.sum()

    overall_acc = correct_total / count_total
    print(f"  Overall non-anchor classification accuracy: {correct_total}/{count_total} = {overall_acc:.1%}")

    with np.errstate(invalid="ignore"):
        per_sector_acc = np.where(count_per_sector > 0, correct_per_sector / count_per_sector, np.nan)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(np.arange(engine.num_bs), per_sector_acc * 100)
    ax.axhline(overall_acc * 100, color="red", linestyle="--", label=f"overall={overall_acc:.1%}")
    ax.set_xlabel("Sector")
    ax.set_ylabel("Non-anchor classification accuracy [%]")
    ax.set_title("Radio-map region-classification accuracy per sector")
    ax.set_xticks(np.arange(engine.num_bs))
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    path = os.path.join(OUT_DIR, "radio_map_accuracy.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    cfg = load_config()
    torch.manual_seed(0)
    engine = SimulationEngine(cfg)
    print(f"{engine.num_bs} sectors, {engine.num_ut} UEs")

    plot_region_maps(engine)

    ok2 = check_region_info_provider()
    ok3 = check_coverage_reward_tracker()
    print(f"\nParts 2-3 overall: {'ALL PASS' if (ok2 and ok3) else 'SOME FAILED'}")

    check_anchor_sampling_accuracy()
    check_radio_map_accuracy()


if __name__ == "__main__":
    main()
