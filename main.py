"""Run Adaptive Legacy and DRL tilt-control experiments.

Each interval uses one mobility snapshot and channel draw. DRL supports
Double-DQN, PPO with quantized continuous actions, and a random baseline.
Decisions use immediate pre/post-action measurements on the same snapshot.

Run: python main.py
"""

import argparse
import os

import numpy as np
import sionna
import torch

from helpers.utils import LiveMetricsPlot, RepoLogging, get_logger, load_config, save_mobility_animation, tilt_grid
from helpers.simulation_engine import SimulationEngine

# Logging and command-line arguments
_parser = argparse.ArgumentParser()
_parser.add_argument("--model", choices=["mlp", "wesn", "rnn", "random", "ppo"], default=None,
                     help="Set the network (mlp/wesn/rnn), or select the random or PPO policy.")
_parser.add_argument("--hidden-sizes", type=int, nargs="+", default=None,
                     help="Set the MLP hidden layer widths, e.g. --hidden-sizes 256.")
_parser.add_argument("--no-state-tilt", action="store_true",
                     help="Drop own and neighbor tilt from the region_aligned state.")
_parser.add_argument("--algorithm", choices=["drl", "adaptive_legacy"], required=True,
                     help="Run DRL or Adaptive Legacy and save the selected algorithm's results.")
_parser.add_argument("--async-schedule", choices=["sync", "async"], default=None,
                     help="Update all sectors together (sync) or sequentially (async).")
_parser.add_argument("--reward-type", choices=["global", "delta_covered"], default=None,
                     help="Use the network coverage ratio (global) or the change in covered-UE count "
                          "(delta_covered).")
_parser.add_argument("--state-type",
                     choices=["region_aligned", "cell_aligned",
                             "measurement_only"],
                     default=None,
                     help="Select regional, per-cell, or measurement-only observations.")
_parser.add_argument("--spatial-grid-cell-size-m", type=float, default=None,
                     help="Set the per-sector rhombus grid's target cell side length [m]. "
                          "Coarser values reduce region/radio-map classification resolution.")
_parser.add_argument("--hotspot-near-dist-m", type=float, default=None,
                     help="Set the near/mid radial cutoff [m].")
_parser.add_argument("--hotspot-far-dist-m", type=float, default=None,
                     help="Set the mid/far radial cutoff [m].")
_parser.add_argument("--rsrp-threshold-dbm", type=float, default=None,
                     help="Set the minimum serving RSRP for coverage [dBm], in addition to the SINR "
                          "threshold.")
_parser.add_argument("--tx-power-dbm", type=float, default=None,
                     help="Set transmit power per BS sector [dBm].")
_parser.add_argument("--carrier-frequency-ghz", type=float, default=None,
                     help="Set the channel carrier frequency [GHz].")
_parser.add_argument("--non-anchor-region-handling", choices=["exclude", "radio_map"], default=None,
                     help="Exclude non-anchor UEs from regional features, or infer their regions "
                          "using the radio map.")
_parser.add_argument("--region-sector-mode", choices=["serving", "geographic"], default=None,
                     help="Group region accounting by serving or geographic sector.")
_parser.add_argument("--cluster-mobility-mode",
                     choices=["hotspot_demand-periodic", "hotspot_demand-markov"],
                     default=None,
                     help="Cycle hotspot demand states periodically or sample transitions from a "
                          "Markov matrix.")
_parser.add_argument("--num-ut", type=int, default=None,
                     help="Set the total UE count (topology.num_ut).")
_parser.add_argument("--num-clusters-per-sector", type=int, default=None,
                     help="Set mobility.common.num_clusters_per_sector.")
_parser.add_argument("--scenario", choices=["rma", "uma", "umi"], default=None,
                     help="Select the RMa, UMa, or UMi channel scenario. Other geometry and tilt "
                          "settings remain as configured.")
_parser.add_argument("--tilt-step-deg", type=float, default=None,
                     help="Set the tilt-sweep spacing [deg] without changing its endpoints.")
_parser.add_argument("--downtilt-start-deg", type=float, default=None,
                     help="Set the tilt-sweep start angle [deg].")
_parser.add_argument("--downtilt-end-deg", type=float, default=None,
                     help="Set the tilt-sweep end angle [deg].")
_parser.add_argument("--device", choices=["cuda:0", "cpu"], default=None,
                     help="Set the Sionna simulation device. Defaults to CUDA when available, "
                          "otherwise CPU; DRL uses its separate device setting.")
_parser.add_argument("--cpu-threads", type=int, default=8,
                     help="Set the PyTorch CPU thread count (default: 8).")
RepoLogging.add_argument(_parser)
_args = _parser.parse_args()
torch.set_num_threads(_args.cpu_threads)
RepoLogging.configure(_args.log_level, overrides=RepoLogging.parse_overrides(_args.log_level_override))
logger = get_logger(__name__)

sionna.phy.config.precision = "single"
DEVICE = _args.device if _args.device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
sionna.phy.config.device = DEVICE

# Configuration and scenario overrides
CFG = load_config()
if _args.scenario is not None:
    CFG["topology"]["scenario"] = _args.scenario
if _args.downtilt_start_deg is not None:
    CFG["downtilt"]["downtilt_sweep_start_deg"] = _args.downtilt_start_deg
if _args.downtilt_end_deg is not None:
    CFG["downtilt"]["downtilt_sweep_end_deg"] = _args.downtilt_end_deg
if _args.tilt_step_deg is not None:
    CFG["downtilt"]["tilt_step_deg"] = _args.tilt_step_deg
TOPOLOGY_CFG = CFG["topology"]
ANTENNA_CFG = CFG["antenna"]
DOWNTILT_CFG = CFG["downtilt"]
DOWNTILT_SWEEP_DEG = tilt_grid(DOWNTILT_CFG["downtilt_sweep_start_deg"], DOWNTILT_CFG["downtilt_sweep_end_deg"],
                               DOWNTILT_CFG["tilt_step_deg"])
KPI_CFG = CFG["kpi"]
MOBILITY_CFG = CFG["mobility"]
SIMULATION_CFG = CFG["simulation"]
SIMULATION_CFG["run_algorithms"] = _args.algorithm
DRL_CFG = CFG["algorithms"]["drl"]
if _args.model == "random":
    DRL_CFG["policy_name"] = "random"
elif _args.model == "ppo":
    DRL_CFG["policy_name"] = "ppo"
elif _args.model is not None:
    DRL_CFG["network"]["model"] = _args.model
if _args.async_schedule is not None:
    DRL_CFG["async_schedule"] = _args.async_schedule
if _args.reward_type is not None:
    DRL_CFG["reward_type"] = _args.reward_type
if _args.state_type is not None:
    DRL_CFG["state_type"] = _args.state_type
if _args.hidden_sizes is not None:
    DRL_CFG["network"]["hidden_sizes"] = _args.hidden_sizes
if _args.no_state_tilt:
    DRL_CFG["state_include_tilt"] = False
if _args.rsrp_threshold_dbm is not None:
    KPI_CFG["rsrp_threshold_dbm"] = _args.rsrp_threshold_dbm
if _args.tx_power_dbm is not None:
    CFG["channel"]["bs_tx_power_dbm"] = _args.tx_power_dbm
if _args.carrier_frequency_ghz is not None:
    CFG["channel"]["carrier_frequency"] = _args.carrier_frequency_ghz * 1e9
if _args.spatial_grid_cell_size_m is not None:
    CFG["topology"]["spatial_grid_cell_size_m"] = _args.spatial_grid_cell_size_m
if _args.hotspot_near_dist_m is not None:
    CFG["topology"]["hotspot_near_dist_m"] = _args.hotspot_near_dist_m
if _args.hotspot_far_dist_m is not None:
    CFG["topology"]["hotspot_far_dist_m"] = _args.hotspot_far_dist_m
if _args.num_ut is not None:
    CFG["topology"]["num_ut"] = _args.num_ut
if _args.non_anchor_region_handling is not None:
    DRL_CFG["non_anchor_region_handling"] = _args.non_anchor_region_handling
if _args.region_sector_mode is not None:
    DRL_CFG["region_sector_mode"] = _args.region_sector_mode
if _args.cluster_mobility_mode is not None:
    MOBILITY_CFG["common"]["cluster_mobility_mode"] = _args.cluster_mobility_mode
if _args.num_clusters_per_sector is not None:
    MOBILITY_CFG["common"]["num_clusters_per_sector"] = _args.num_clusters_per_sector

_out_name_parts = ["main"]
if _args.algorithm == "adaptive_legacy":
    _out_name_parts.append("adaptive_legacy")
if _args.scenario is not None:
    _out_name_parts.append(_args.scenario)
if _args.downtilt_start_deg is not None or _args.downtilt_end_deg is not None:
    _out_name_parts.append(f"tilt{DOWNTILT_CFG['downtilt_sweep_start_deg']:g}to{DOWNTILT_CFG['downtilt_sweep_end_deg']:g}")
if _args.tilt_step_deg is not None:
    _out_name_parts.append(f"step{_args.tilt_step_deg:g}")
if _args.model is not None:
    _out_name_parts.append(_args.model)
if _args.async_schedule is not None:
    _out_name_parts.append(_args.async_schedule)
if _args.reward_type is not None:
    _out_name_parts.append(_args.reward_type)
if _args.state_type is not None:
    _out_name_parts.append(_args.state_type)
if _args.hidden_sizes is not None:
    _out_name_parts.append("h" + "x".join(str(h) for h in _args.hidden_sizes))
if _args.no_state_tilt:
    _out_name_parts.append("no_tilt")
if _args.spatial_grid_cell_size_m is not None:
    _out_name_parts.append(f"cell{_args.spatial_grid_cell_size_m:g}m")
if _args.hotspot_near_dist_m is not None:
    _out_name_parts.append(f"near{_args.hotspot_near_dist_m:g}m")
if _args.hotspot_far_dist_m is not None:
    _out_name_parts.append(f"far{_args.hotspot_far_dist_m:g}m")
if _args.rsrp_threshold_dbm is not None:
    _out_name_parts.append(f"rsrp{_args.rsrp_threshold_dbm:g}")
if _args.tx_power_dbm is not None:
    _out_name_parts.append(f"tx{_args.tx_power_dbm:g}")
if _args.carrier_frequency_ghz is not None:
    _out_name_parts.append(f"freq{_args.carrier_frequency_ghz:g}ghz")
if _args.non_anchor_region_handling is not None:
    _out_name_parts.append(_args.non_anchor_region_handling)
if _args.region_sector_mode is not None:
    _out_name_parts.append(_args.region_sector_mode)
if _args.num_ut is not None:
    _out_name_parts.append(f"numut{_args.num_ut}")
if _args.num_clusters_per_sector is not None:
    _out_name_parts.append(f"clusters{_args.num_clusters_per_sector}")
if _args.cluster_mobility_mode is not None:
    _, _mobility_submode = _args.cluster_mobility_mode.split("-", 1)
    _out_name_parts.append(_mobility_submode)
_out_name = "_".join(_out_name_parts)
OUT_DIR = os.path.join(os.path.dirname(__file__), "results", _out_name)

# Environment seeds: topology, mobility, UE placement, and channel draws.
sionna.phy.config.seed = SIMULATION_CFG["environment_seed"]


def main():
    logger.function("main start")

    # Log configuration
    os.makedirs(OUT_DIR, exist_ok=True)
    logger.info(
        f"Device={DEVICE}; scenario={TOPOLOGY_CFG['scenario']}; {TOPOLOGY_CFG['num_rings']} ring(s); "
        f"{TOPOLOGY_CFG['num_ut']} UEs; tilts={DOWNTILT_SWEEP_DEG.tolist()}; "
        f"threshold={KPI_CFG['coverage_threshold_db']:g} dB"
    )
    logger.info(
        f"History={SIMULATION_CFG['num_tilt_control_intervals']} tilt control intervals "
        f"(one measurement/interval); mobility={MOBILITY_CFG['common']['cluster_mobility_mode']}"
    )

    # Configure environment
    engine = SimulationEngine(CFG)
    logger.debug(f"main: engine constructed, num_bs={engine.num_bs}")
    # Member counts are derived during construction; report the per-cluster range.
    ues_lo, ues_hi = min(engine.num_ues_per_cluster), max(engine.num_ues_per_cluster)
    ues_desc = f"{ues_lo}" if ues_lo == ues_hi else f"{ues_lo}-{ues_hi}"
    logger.info(f"{MOBILITY_CFG['common']['num_clusters_per_sector']} clusters/sector x "
               f"{ues_desc} UEs/cluster")

    # Run tilt-control experiments
    live_plot = LiveMetricsPlot(OUT_DIR)
    checkpoint_path = os.path.join(OUT_DIR, "data.npz")
    results = engine.run_simulation(live_plot=live_plot, checkpoint_path=checkpoint_path)
    live_plot.close()
    logger.debug("main: run_simulation done, live_plot closed")

    is_drl = _args.algorithm == "drl"
    if is_drl and engine.diagnostics_logger is not None:
        diagnostics_out_dir = os.path.join(OUT_DIR, engine.diagnostics_out_subdir)
        engine.diagnostics_logger.flush(diagnostics_out_dir)
        logger.info(f"main: DRL diagnostics flushed to {diagnostics_out_dir}")

    # Extract results
    position_history = results["position_history"]
    ref_xy_history = results["ref_xy_history"]
    if is_drl:
        coverage = results["coverage_drl"]
        sinr_percentiles_algo = results["sinr_percentiles_drl"]
        tilt_deg_history = results["drl_tilt_deg_history"]
        drl_reward_history = results["drl_reward_history"]
        drl_overshoot_history = results["drl_overshoot_history"]
        drl_loss_per_interval = results["drl_loss_per_interval"]
    else:
        coverage = results["coverage_adaptive_legacy"]
        sinr_percentiles_algo = results["sinr_percentiles_adaptive_legacy"]
        tilt_deg_history = results["adaptive_legacy_tilt_deg_history"]
    logger.debug("main: results dict unpacked")

    # Save the first realization's animation using the active mobility model's radius.
    topology = engine.topology
    deviation_radius = engine.mobility.deviation_radius
    member_group_idx = getattr(engine.mobility, "member_group_idx", None)
    save_mobility_animation(CFG, OUT_DIR, topology, position_history, ref_xy_history, deviation_radius,
                            member_group_idx)

    # Print evaluation results (time evolution)
    logger.info(f"Mean coverage (full run): {_args.algorithm}={coverage.mean():.4f}")
    changes_per_sector = np.count_nonzero(np.diff(tilt_deg_history, axis=0), axis=0)
    num_transitions = SIMULATION_CFG["num_tilt_control_intervals"] - 1
    logger.debug(f"main: tilt-change counts computed over {num_transitions} transitions")
    logger.info(
        f"{_args.algorithm} tilt changes per sector: min={changes_per_sector.min()}, "
        f"max={changes_per_sector.max()}, mean={changes_per_sector.mean():.1f} "
        f"(over {num_transitions} interval transitions)"
    )

    # Print steady-state comparison results
    steady_state_episodes = SIMULATION_CFG["steady_state_episodes"]
    steady = slice(-steady_state_episodes, None)
    logger.info(f"Mean coverage (last {steady_state_episodes} intervals -- steady state): "
               f"{_args.algorithm}={coverage[steady].mean():.4f}")

    # Save final evaluation arrays and metadata to the checkpoint path.
    save_kwargs = dict(
        sinr_percentiles=np.asarray(KPI_CFG["sinr_percentiles"]),
        downtilt_sweep_deg=DOWNTILT_SWEEP_DEG,
        coverage_threshold_db=KPI_CFG["coverage_threshold_db"],
        num_tilt_control_intervals=SIMULATION_CFG["num_tilt_control_intervals"],
        steady_state_episodes=steady_state_episodes,
        mobility_model=MOBILITY_CFG["common"]["cluster_mobility_mode"],
        num_bs=topology.num_bs,
        position_history=position_history, ref_xy_history=ref_xy_history,
    )
    if is_drl:
        save_kwargs.update(
            coverage_drl=coverage, sinr_percentiles_drl=sinr_percentiles_algo,
            drl_tilt_deg_history=tilt_deg_history, drl_reward_history=drl_reward_history,
            drl_overshoot_history=drl_overshoot_history, drl_loss_per_interval=drl_loss_per_interval,
            policy_name=DRL_CFG["policy_name"],
        )
    else:
        save_kwargs.update(
            coverage_adaptive_legacy=coverage, sinr_percentiles_adaptive_legacy=sinr_percentiles_algo,
            adaptive_legacy_tilt_deg_history=tilt_deg_history,
        )
    np.savez(checkpoint_path, **save_kwargs)
    logger.info(f"Saved: {checkpoint_path}")
    logger.function("main end")


if __name__ == "__main__":
    main()
