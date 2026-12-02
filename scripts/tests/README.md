# Verification suite

Five phases, each building on the previous one's confirmed-good output, so the
whole set reads as one story: start from ground-truth geometry, confirm the
radio physics (including how tilt -- own and neighbors' -- actually moves
coverage), show how UEs behave, show how we turn their measurements into
DRL-ready state, then show the whole system closing the loop.

Every script is self-contained (`python scripts/tests/<name>.py`) and saves
its plots under `results/tests/<same-name-as-the-script>/`. `results/` is
gitignored in general, but the specific images embedded below are each given
an explicit `.gitignore` exception and committed, so they render here and on
GitHub without needing to run anything locally first. Re-running a script
regenerates its images in place -- commit the updated files if you want the
new version checked in.

## Phase 1 -- Network geometry

`phase1_topology.py` -- `helpers/topology/cellular_topology.py`. Hex grid, sector
boundaries, rhombus grid, adjacency. No randomness; this is the fixed
geometry every later phase builds on.

![hex topology](../../results/tests/phase1_topology/hex_topology.png)

## Phase 2 -- Radio environment physics and tilt sensitivity

`phase2_antenna_pattern.py`, `phase2_tilt_effect.py` -- `helpers/
electrical_downtilt.py`. Antenna element/panel pattern shape and how it
rotates with tilt.

![element pattern](../../results/tests/phase2_antenna_pattern/element_pattern.png)
![tilt effect](../../results/tests/phase2_tilt_effect/tilt_effect.png)

`phase2_tilt_sensitivity.py` -- `helpers/measurement/kpi_manager.py`, `helpers/
channel_state.py`'s `LargeScaleChannel`. Four things:

- Flip-rate sensitivity: which grid locations' coverage outcome actually
  depends on tilt, vs. locations where it never would.

  ![flip rate summary](../../results/tests/phase2_tilt_sensitivity/flip_rate_summary.png)

- RSRP vs. distance, SINR vs. own tilt -- basic physical sanity.

  ![RSRP/SINR vs distance and tilt](../../results/tests/phase2_tilt_sensitivity/rsrp_sinr_vs_distance_tilt.png)

- Own-tilt effect on coverage by near/mid/far region -- does downtilting
  sector 0 gain/lose coverage the way geometry predicts. Currently
  region-only -- the azimuthal breakdown this was meant to also cover (how
  tilt's effect varies by direction within the sector, not just by distance)
  hasn't been added back yet.

  ![own-tilt effect by region](../../results/tests/phase2_tilt_sensitivity/own_tilt_by_region.png)

- Neighbor-tilt effect -- a full own x neighbor1 x neighbor2 factorial over
  sector 0 and its two REAL geometric neighbors, showing how much coverage
  moves from each neighbor's tilt alone.

  ![neighbor tilt factorial](../../results/tests/phase2_tilt_sensitivity/neighbor_tilt_factorial.png)

## Phase 3 -- UE population, mobility, and LOS response

`phase3_ue_mobility.py` -- `helpers/topology/ue_drop.py`, `helpers/topology/mobility.py`,
`helpers/channel/channel_state.py`'s `LosStatePersistence`. Builds on Phase 1's
geometry.

UE placement density/footprint and indoor/outdoor split:

![UE placement](../../results/tests/phase3_ue_mobility/ue_placement.png)

Cluster reference points holding then jumping between demand regions:

![cluster hold/jump](../../results/tests/phase3_ue_mobility/cluster_hold_jump.png)

LOS state holding steady through a hold and only changing at a jump, shown
side by side with persistence off, where it flip-flops every interval instead:

![LOS persistence](../../results/tests/phase3_ue_mobility/los_persistence.png)

## Phase 4 -- Measurement aggregation, state accuracy, and reward

`phase4_region_info.py` -- `helpers/measurement/region_info_provider.py`. Builds on
Phases 2 and 3 (real KPIs at real UE positions).

The three region-map granularities (near/mid/far, tile, polar) side by side
for sector 0:

![region maps](../../results/tests/phase4_region_info/region_maps.png)

Synthetic correctness checks for `RegionInfoProvider` and
`CoverageRewardTracker` (including a controlled coverage perturbation that
reward must track exactly) -- printed PASS/FAIL, no plot.

Anchor-sampling accuracy under three real stress conditions, all under a
mixed (not pure) demand split so every region is genuinely populated:
**uniform_minimal** (balanced anchor selection, thin ~30% rate),
**crowded_blackout** (the single most-populated region gets zero anchors --
the worst case, where the crowd is exactly where GNSS goes dark), and
**heavy_indoor** (80% indoor UEs, only outdoor UEs anchor). Reports the
anchor-gated occupancy estimate's error against ground truth, per region,
per condition:

![anchor sampling accuracy](../../results/tests/phase4_region_info/anchor_sampling_accuracy.png)

Radio-map non-anchor region-classification accuracy, overall and per sector:

![radio map accuracy](../../results/tests/phase4_region_info/radio_map_accuracy.png)

## Phase 5 -- Closed loop

No dedicated script -- this is `main.py` itself, plus the one existing tool
that already covers it well.

1. Smoke matrix: run `main.py` over every `--algorithm` x `--state-type` x
   `--non-anchor-region-handling` combination (skipping polar + radio_map,
   which is guarded incompatible):
   ```
   for algorithm in drl adaptive_legacy; do
     for state_type in region_aligned cell_aligned polar_whole_neighbor polar_region_neighbor; do
       for handling in exclude radio_map; do
         [ "$handling" = radio_map ] && [[ "$state_type" == polar_* ]] && continue
         python main.py --device cuda:0 --model random --algorithm "$algorithm" \
           --state-type "$state_type" --non-anchor-region-handling "$handling"
       done
     done
   done
   ```
2. `../drl_diagnostics_report.py <run_dir>` -- the standing answer to "verify
   state and reward from a real training run": per-feature bounds/frozen-
   feature/percentile-ordering checks, state heatmaps, the global reward
   curve, and action/Q-value/regret diagnostics. One documented limitation,
   stated in its own `reward/README.txt`: there is no per-sector local/
   global reward decomposition instrumented anywhere in the codebase, so
   reward verification stops at the single global coverage-ratio signal.

## Unrelated to the phase story

`test_cartpole_wesn_dqn.py` -- a CartPole-v1 sanity check for the DQN/WESN
machinery itself (`drl/dqn.py`, `algorithm/wesn.py`),
deliberately independent of the tilt-control pipeline. Lives here for
convenience, not part of the five phases above.
