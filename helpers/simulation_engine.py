"""Configure and run Adaptive Legacy and DRL tilt-control comparisons.

Each interval uses one mobility snapshot and channel draw. DRL decisions
resolve power before and after applying actions to that shared snapshot.
Synchronous scheduling updates all sectors together; asynchronous scheduling
updates sectors sequentially so later decisions see earlier tilt changes.

SimulationEngine owns topology, mobility, channel state, controllers, and
result histories. KpiManager computes radio metrics from state and tilts.
"""

import os

import numpy as np
import torch

from sionna.phy.channel.tr38901 import Antenna, AntennaArray, RMa, UMa, UMi
from sionna.phy.channel.utils import set_3gpp_scenario_parameters
from sionna.phy.constants import BOLTZMANN_CONSTANT

from drl.diagnostics import DrlDiagnosticsLogger
from drl.factory import create_policy
from drl.interface import cell_state_feature_names, compute_cell_state, compute_polar_regional_neighbor_state, \
    compute_region_state, compute_reward, num_features_for, polar_regional_neighbor_state_feature_names, \
    state_feature_names, tilt_idx_to_deg
from .cellular_topology import CellularTopology
from .channel_state import LargeScaleChannel, LosStatePersistence
from .electrical_downtilt import ElectricalDowntilt
from .kpi_manager import KpiManager
from .mobility import HotspotDemandMobility, ReferencePointGroupMobility, build_sector_biased_transition_matrix
from .region_info_provider import (
    CoverageRewardTracker, NEAR_MID_FAR_REGION_NAMES, RegionInfoProvider,
    build_near_mid_far_map, build_single_region_map, build_tile_map, classify_non_anchor_regions,
)
from .tilt_controller import AdaptiveLegacyTiltController, RLTiltController
from .ue_drop import UeDropper
from .utils import get_logger

logger = get_logger(__name__)

_SCENARIO_CHANNEL_MODEL = {"umi": UMi, "uma": UMa, "rma": RMa}

# Radial near/mid/far cutoffs [m], overridden by scenario settings.
# Used to calibrate hotspot regions and polar observation bins.
_HOTSPOT_NEAR_DIST_M = 174.2
_HOTSPOT_FAR_DIST_M = 230.0


class SimulationEngine:
    """Configure the environment and controllers, then evaluate both methods per interval."""

    def __init__(self, cfg, topology=None):
        """
        :param topology: optional pre-built CellularTopology -- if given,
            used as-is instead of building one from cfg["topology"] (e.g. a
            truncated single-site topology for a small-scale diagnostic).
        """
        # Configuration
        topology_cfg = cfg["topology"]
        antenna_cfg = cfg["antenna"]
        downtilt_cfg = cfg["downtilt"]
        channel_cfg = cfg["channel"]
        kpi_cfg = cfg["kpi"]
        mobility_cfg = cfg["mobility"]
        simulation_cfg = cfg["simulation"]
        adaptive_legacy_cfg = cfg["algorithms"]["adaptive_legacy"]
        drl_cfg = cfg["algorithms"]["drl"]

        scenario = topology_cfg["scenario"]
        num_rings = topology_cfg["num_rings"]
        num_ut = topology_cfg["num_ut"]
        ut_height = topology_cfg["ut_height"]
        self.region_definition_method = topology_cfg.get("region_definition_method", "radial")
        assert self.region_definition_method in ("radial", "sinr"), \
            f"region_definition_method={self.region_definition_method!r} must be 'radial' or 'sinr'"
        m = antenna_cfg["m"]
        antenna_window = antenna_cfg["antenna_window"]
        azimuth_offset_deg = antenna_cfg.get("azimuth_offset_deg", 0.0)
        bs_tx_power_dbm = channel_cfg["bs_tx_power_dbm"]
        channel_bandwidth_prb = channel_cfg["channel_bandwidth_prb"]
        temperature = channel_cfg["temperature"]
        noise_figure_db = channel_cfg["noise_figure_db"]
        carrier_frequency = channel_cfg["carrier_frequency"]
        self.force_los = channel_cfg.get("force_los")
        disable_shadow_fading = channel_cfg.get("disable_shadow_fading", False)
        # Optional cluster-based LOS persistence; applied after channel topology updates.
        self.los_state_persistence = (
            LosStatePersistence() if channel_cfg.get("los_state_persistence_enabled", False) else None)
        environment_seed = simulation_cfg["environment_seed"]
        mobility_common_cfg = mobility_cfg["common"]
        mobility_rpgm_cfg = mobility_cfg["rpgm"]
        num_clusters_per_sector = mobility_common_cfg["num_clusters_per_sector"]
        # Derive cluster member counts from num_ut and topology below.
        member_walk_step_frac = mobility_common_cfg["member_walk_step_frac"]
        # Parse mobility mode as "<family>-<submode>".
        cluster_mobility_mode = mobility_common_cfg["cluster_mobility_mode"]
        assert "-" in cluster_mobility_mode, \
            (f"cluster_mobility_mode must be '<family>-<submode>' (e.g. 'rpgm-random', "
            f"'hotspot_demand-markov'), got {cluster_mobility_mode!r} -- the old bare "
            f"'random'/'periodic'/'markov'/'hotspot_demand' values were replaced 2026-10-01")
        mobility_family, mobility_submode = cluster_mobility_mode.split("-", 1)
        assert mobility_family in ("rpgm", "hotspot_demand"), \
            f"cluster_mobility_mode must start with 'rpgm-' or 'hotspot_demand-', got {cluster_mobility_mode!r}"
        deviation_radius_frac_area = mobility_rpgm_cfg["deviation_radius_frac_area"]
        cluster_radius_max_m = mobility_rpgm_cfg["cluster_radius_max_m"]
        num_waypoints = mobility_rpgm_cfg["num_waypoints"]
        waypoint_hold_steps = mobility_rpgm_cfg["waypoint_hold_steps"]
        waypoint_transition_matrix = mobility_rpgm_cfg["waypoint_transition_matrix"]

        self.downtilt_sweep_deg = np.arange(
            downtilt_cfg["downtilt_sweep_start_deg"],
            downtilt_cfg["downtilt_sweep_end_deg"] + downtilt_cfg["tilt_step_deg"],
            downtilt_cfg["tilt_step_deg"],
        )
        self.coverage_threshold_db = kpi_cfg["coverage_threshold_db"]
        self.rsrp_threshold_dbm = kpi_cfg.get("rsrp_threshold_dbm")
        self.ho_mode = kpi_cfg.get("ho_mode", "a3_hysteresis")
        assert self.ho_mode in ("max_rsrp", "a3_hysteresis"), "kpi.ho_mode must be 'max_rsrp' or 'a3_hysteresis'"
        self.a3_hysteresis_db = kpi_cfg.get("a3_hysteresis_db", 3.0)
        self.sinr_percentiles = kpi_cfg["sinr_percentiles"]
        self.adaptive_legacy_overlap_margin_db = adaptive_legacy_cfg["overlap_margin_db"]
        self.adaptive_legacy_edge_percentile = adaptive_legacy_cfg["edge_percentile"]
        self.adaptive_legacy_tilt_step_deg = downtilt_cfg["tilt_step_deg"]
        self.adaptive_legacy_os_threshold = adaptive_legacy_cfg["os_threshold"]
        self.adaptive_legacy_bc_threshold = adaptive_legacy_cfg["bc_threshold"]
        self.num_ut = num_ut
        # Keep independent handover histories for each algorithm.
        # An index of -1 denotes a UE without prior attachment.
        self._serving_idx = {name: np.full((1, num_ut), -1, dtype=int)
                             for name in ("adaptive_legacy", "drl")}
        self.num_tilt_control_intervals = simulation_cfg["num_tilt_control_intervals"]
        self.run_algorithms = simulation_cfg["run_algorithms"]
        assert self.run_algorithms in ("drl", "adaptive_legacy"), \
            "simulation.run_algorithms must be 'drl' or 'adaptive_legacy'"
        self.policy_name = drl_cfg["policy_name"]
        self.algorithm_seed = drl_cfg["algorithm_seed"]
        self.state_type = drl_cfg["state_type"]
        self.reward_type = drl_cfg["reward_type"]
        self.dqn_kwargs = dict(drl_cfg["dqn"])
        # Use quantization to build the action grid; do not forward it to Ppo.
        self.ppo_kwargs = {k: v for k, v in drl_cfg.get("ppo", {}).items() if k != "tilt_quantization_deg"}
        # PPO uses a separate quantization grid; DQN and random use the tilt sweep.
        if self.policy_name == "ppo":
            ppo_cfg = drl_cfg.get("ppo", {})
            quantization_deg = ppo_cfg.get("tilt_quantization_deg", 0.1)
            theta_min, theta_max = self.downtilt_sweep_deg.min(), self.downtilt_sweep_deg.max()
            n_steps = int(round((theta_max - theta_min) / quantization_deg))
            self.drl_action_grid_deg = theta_min + quantization_deg * np.arange(n_steps + 1)
        else:
            self.drl_action_grid_deg = self.downtilt_sweep_deg
        self.async_schedule = drl_cfg["async_schedule"]
        diagnostics_cfg = drl_cfg.get("diagnostics", {})
        self.diagnostics_enabled = diagnostics_cfg.get("enabled", False)
        self.diagnostics_log_q_values = diagnostics_cfg.get("log_q_values", True)
        self.diagnostics_log_oracle_comparison = diagnostics_cfg.get("log_oracle_comparison", True)
        if self.policy_name == "ppo" and self.diagnostics_log_oracle_comparison:
            # Disable oracle comparisons for PPO: its action indices use a different grid.
            logger.warning("SimulationEngine: diagnostics.log_oracle_comparison disabled for policy_name=ppo "
                          "(oracle power_table uses the coarse downtilt_sweep_deg grid, incompatible with "
                          "ppo's own finer drl_action_grid_deg)")
            self.diagnostics_log_oracle_comparison = False
        self.diagnostics_out_subdir = diagnostics_cfg.get("out_subdir", "diagnostics")

        hotspot_cfg = mobility_cfg.get("hotspot", {})

        # Set scenario params
        min_bs_ut_dist, isd, bs_height, min_ut_height, max_ut_height, indoor_probability, _, _ = \
            set_3gpp_scenario_parameters(scenario)
        # Validate the configured UE height against the scenario limits.
        assert min_ut_height.item() <= ut_height <= max_ut_height.item(), (
            f"topology.ut_height={ut_height} is outside scenario {scenario!r}'s own 3GPP height range "
            f"[{min_ut_height.item()}, {max_ut_height.item()}]"
        )
        outdoor_ue_ratio_override = topology_cfg.get("outdoor_ue_ratio_override")
        outdoor_ratio = (1.0 - float(indoor_probability.item())) if outdoor_ue_ratio_override is None \
            else float(outdoor_ue_ratio_override)
        outdoor_gnss_prob = topology_cfg["outdoor_gnss_prob"]
        indoor_gnss_prob = topology_cfg["indoor_gnss_prob"]
        scenario_params = {
            "isd": isd,
            "bs_height": bs_height,
            "min_bs_ut_dist": min_bs_ut_dist,
        }

        # Cellular topology -- batch_size=1, one measurement per interval.
        self.topology = topology if topology is not None else \
            CellularTopology(scenario_params, num_rings=num_rings, batch_size=1,
                            azimuth_offset_deg=azimuth_offset_deg)
        self.num_bs = self.topology.num_bs
        self.ut_height = ut_height

        # Split num_ut across all clusters as evenly as possible;
        # the first remainder clusters receive one extra member.
        clusters_total = self.num_bs * num_clusters_per_sector
        assert num_ut >= clusters_total, (
            f"topology.num_ut ({num_ut}) must be at least num_bs * mobility.num_clusters_per_sector "
            f"({self.num_bs} * {num_clusters_per_sector} = {clusters_total}) -- every cluster needs "
            "at least 1 member.")
        base, remainder = divmod(num_ut, clusters_total)
        num_ues_per_cluster = [base + 1] * remainder + [base] * (clusters_total - remainder)
        # Keep a per-cluster list even when all member counts are equal.
        self.num_ues_per_cluster = num_ues_per_cluster
        self.distance_threshold_m = float(self.topology.grid.cell_radius)

        # Build the spatial grid before generating region-constrained waypoints.
        spatial_grid_cell_size_m = topology_cfg["spatial_grid_cell_size_m"]
        self.grid_points, self.grid_n = self.topology.build_sector_rhombus_grid(spatial_grid_cell_size_m)
        self.num_grid_cells = self.grid_n * self.grid_n

        # Derive the standard region count from the near/mid/far partition.
        self.num_own_regions = len(NEAR_MID_FAR_REGION_NAMES)
        # Buffer waypoint exclusion distances by the maximum cluster radius.
        # The area-based deviation radius applies only to RPGM modes.
        if mobility_family != "hotspot_demand":
            deviation_radius = deviation_radius_frac_area * self.topology.default_drop_radius
            assert deviation_radius <= cluster_radius_max_m, (
                f"deviation_radius ({deviation_radius:.2f}m, from deviation_radius_frac_area) exceeds "
                f"cluster_radius_max_m ({cluster_radius_max_m:.2f}m) -- the waypoint exclusion-zone buffer "
                "assumes clusters never grow past this cap")
        waypoint_exclusion_radius = float(self.topology.min_bs_ut_dist) + cluster_radius_max_m

        # Antenna and radio setup precedes region calibration and UE placement.
        bs_array = AntennaArray(
            num_rows=m, num_cols=1, polarization="single", polarization_type="V",
            antenna_pattern="38.901", carrier_frequency=carrier_frequency,
        )
        ut_array = Antenna(
            polarization="single", polarization_type="V",
            antenna_pattern="omni", carrier_frequency=carrier_frequency,
        )

        # Electrical downtilts
        sector_etilts = [
            ElectricalDowntilt(bs_array, carrier_frequency=carrier_frequency,
                              downtilt_deg=self.downtilt_sweep_deg[0], window=antenna_window)
            for _ in range(self.num_bs)
        ]

        # Channel model
        channel_model_cls = _SCENARIO_CHANNEL_MODEL[scenario]
        channel_model_kwargs = dict(
            carrier_frequency=carrier_frequency, bs_array=bs_array, ut_array=ut_array,
            direction="downlink", enable_pathloss=True, enable_shadow_fading=not disable_shadow_fading,
        )
        if scenario != "rma":
            channel_model_kwargs["o2i_model"] = "low"
        # Retain antenna settings for the separate SINR-calibration channel.
        self._channel_model_cls = channel_model_cls
        self._channel_model_kwargs = channel_model_kwargs
        self.channel_model = channel_model_cls(**channel_model_kwargs)
        self.large_scale_channel = LargeScaleChannel(self.channel_model)

        # Tx/noise power
        bs_tx_power_w = 10 ** ((bs_tx_power_dbm - 30.0) / 10.0)
        channel_bandwidth_hz = channel_bandwidth_prb * 12 * 30e3
        noise_power_w = BOLTZMANN_CONSTANT * temperature * channel_bandwidth_hz * 10 ** (noise_figure_db / 10.0)

        # Sites/sectors share the same (x, y) geometry
        bs_xy = self.topology.bs_loc[0, :, :2].detach()

        # KPI manager -- adjacency is pure geometry, computed by CellularTopology
        self.kpi_manager = KpiManager(sector_etilts, bs_tx_power_w, noise_power_w, bs_xy,
                                      self.topology.neighbor_ids, self.topology.max_neighbors,
                                      self.topology.sector_adjacency)

        # Calibrate region masks before placing UEs.
        self._calibrate_hotspot_region_lut()

        # Initial locations and single mobility instance (one measurement/interval).
        environment_generator = torch.Generator(device=self.topology.bs_loc.device)
        environment_generator.manual_seed(environment_seed)

        if mobility_family == "hotspot_demand":
            hotspot_deviation_radius = hotspot_cfg["deviation_radius_m"]
            # Optional sector biases define per-sector demand transition matrices.
            # When supplied, sector_bias takes precedence over transition_matrix.
            sector_bias = hotspot_cfg.get("sector_bias")
            if sector_bias is not None:
                hotspot_transition_matrix = build_sector_biased_transition_matrix(
                    num_states=len(hotspot_cfg["demand_states"]), sector_bias=sector_bias,
                    bias_strength=hotspot_cfg.get("sector_bias_strength", 0.7))
            else:
                hotspot_transition_matrix = hotspot_cfg.get("transition_matrix")
            self.mobility = HotspotDemandMobility(
                topo=self.topology, generator=environment_generator,
                num_clusters_per_sector=num_clusters_per_sector,
                num_ues_per_cluster=num_ues_per_cluster, ut_height=ut_height,
                deviation_radius=hotspot_deviation_radius,
                deviation_radius_tangential=hotspot_cfg.get("deviation_radius_tangential_m"),
                member_walk_step=member_walk_step_frac * hotspot_deviation_radius,
                hotspot_hold_steps=hotspot_cfg["hotspot_hold_steps"], demand_states=hotspot_cfg["demand_states"],
                state_transition_mode=mobility_submode,
                transition_matrix=hotspot_transition_matrix,
            )
        else:
            sampler = UeDropper(self.topology, generator=environment_generator)
            start_xy_list = sampler.cluster_centers(num_clusters_per_sector,
                                                    min_dist_from_site=waypoint_exclusion_radius)
            initial_ut_loc, member_group_idx = sampler.clustered(
                start_xy_list, num_ues_per_cluster, deviation_radius, ut_height,
            )
            start_xy_arr = np.asarray(start_xy_list, dtype=float)
            home_sector, _ = self.topology.assign_to_sector_rhombus_grid(start_xy_arr)
            self.mobility = ReferencePointGroupMobility(
                initial_ut_loc, member_group_idx, start_xy_list,
                deviation_radius=deviation_radius, member_walk_step=member_walk_step_frac * deviation_radius,
                topo=self.topology, generator=environment_generator,
                cluster_mobility_mode=mobility_submode,
                num_waypoints=num_waypoints, waypoint_hold_steps=waypoint_hold_steps,
                waypoint_transition_matrix=waypoint_transition_matrix,
                cluster_home_sector=home_sector,
                waypoint_min_dist_from_site=waypoint_exclusion_radius,
            )

        # UT orientation and mobility
        self.ut_orientations = torch.zeros(1, num_ut, 3,
                                           dtype=self.topology.bs_loc.dtype, device=self.topology.bs_loc.device)
        self.ut_velocities = torch.zeros_like(self.ut_orientations)
        # Draw indoor/outdoor status once per cluster and broadcast to members.
        # Use the scenario probability unless overridden, with a separate derived seed.
        indoor_rng = np.random.default_rng(environment_seed + 1)
        member_group_idx_np = self.mobility.member_group_idx.detach().cpu().numpy()
        group_ids = np.unique(member_group_idx_np)
        cluster_is_indoor = indoor_rng.random(len(group_ids)) >= outdoor_ratio
        is_indoor = np.zeros(num_ut, dtype=bool)
        for gi, group_id in enumerate(group_ids):
            is_indoor[member_group_idx_np == group_id] = cluster_is_indoor[gi]
        self.in_state = torch.as_tensor(is_indoor, dtype=torch.bool,
                                        device=self.topology.bs_loc.device).unsqueeze(0)

        # Initialization of KPI history arrays.
        n = self.num_tilt_control_intervals
        self.coverage_adaptive_legacy = np.zeros(n)
        self.coverage_drl = np.zeros(n)
        self.sinr_percentiles_adaptive_legacy = np.zeros((len(self.sinr_percentiles), n))
        self.sinr_percentiles_drl = np.zeros((len(self.sinr_percentiles), n))
        self.adaptive_legacy_tilt_deg_history = np.zeros((n, self.num_bs))
        self.drl_tilt_deg_history = np.zeros((n, self.num_bs))

        # DRL-only
        self.drl_reward_history = np.zeros((n, self.num_bs))
        self.drl_overshoot_history = np.zeros((n, self.num_bs))
        self.drl_loss_per_interval = np.full(n, np.nan)
        self.position_history = np.zeros((n, self.num_ut, 3))

        self.has_clusters = hasattr(self.mobility, "ref_xy")
        self.ref_xy_history = (np.zeros((n, self.mobility.ref_xy.shape[0], 2))
                               if self.has_clusters else None)

        # Controllers: initialize Adaptive Legacy at the antenna tilt sweep minimum.
        self.adaptive_legacy_controller = AdaptiveLegacyTiltController(
            num_sectors=self.num_bs,
            initial_tilt_deg=self.downtilt_sweep_deg[0],
            theta_min_deg=self.downtilt_sweep_deg.min(),
            theta_max_deg=self.downtilt_sweep_deg.max(),
            distance_threshold_m=self.distance_threshold_m,
            coverage_threshold_db=self.coverage_threshold_db,
            overlap_margin_db=self.adaptive_legacy_overlap_margin_db,
            edge_percentile=self.adaptive_legacy_edge_percentile,
            tilt_step_deg=self.adaptive_legacy_tilt_step_deg,
            os_threshold=self.adaptive_legacy_os_threshold,
            bc_threshold=self.adaptive_legacy_bc_threshold,
        )

        # Reuse the spatial grid constructed before mobility setup.
        self.tilt_deg_min = float(self.downtilt_sweep_deg.min())
        self.tilt_deg_max = float(self.downtilt_sweep_deg.max())

        # State dimensions and providers
        assert self.state_type in ("region_aligned", "cell_aligned", "polar_whole_neighbor",
                                   "polar_region_neighbor"), \
            "algorithms.drl.state_type must be 'region_aligned', 'cell_aligned', 'polar_whole_neighbor', " \
            "or 'polar_region_neighbor'"
        self.tile_info = None
        num_valid_tiles = None
        if self.state_type == "cell_aligned":
            tile_map, tile_names = build_tile_map(self.topology, self.grid_points, self.num_bs)
            self.tile_info = RegionInfoProvider(self.num_bs, tile_map, tile_names)
            num_valid_tiles = self.tile_info.num_regions

        # Polar providers supply own-bin features; the near/mid/far provider supplies rewards.
        self.polar_info = None
        self.polar_neighbor_info = None
        self.num_polar_bins = None
        if self.state_type in ("polar_whole_neighbor", "polar_region_neighbor"):
            polar_num_azimuthal = drl_cfg.get("polar_num_azimuthal", 5)
            cell_to_polar_bin, polar_bin_names = self._calibrate_polar_lut(polar_num_azimuthal)
            self.polar_info = RegionInfoProvider(self.num_bs, cell_to_polar_bin, polar_bin_names)
            self.num_polar_bins = self.polar_info.num_regions
            # No literal far bin in a polar partition; the neighbor aggregate counts every
            # resolved UE instead, matching the existing region-agnostic fallback.
            single_map, single_names = build_single_region_map(self.num_grid_cells)
            self.polar_neighbor_info = RegionInfoProvider(self.num_bs, single_map, single_names)

        num_features = num_features_for(
            self.state_type, num_own_regions=self.num_own_regions, num_sectors=self.num_bs,
            num_valid_cells=num_valid_tiles, num_polar_bins=self.num_polar_bins,
        )
        self.drl_policy = create_policy(
            self.policy_name, self.num_bs, num_features=num_features,
            num_actions=len(self.drl_action_grid_deg), action_grid_deg=self.drl_action_grid_deg,
            dqn_kwargs=self.dqn_kwargs, ppo_kwargs=self.ppo_kwargs,
            # Default small per-sector networks to CPU; DRL_DEVICE overrides the device.
            algorithm_seed=self.algorithm_seed, device=os.environ.get("DRL_DEVICE", "cpu"),
            expose_diagnostics=self.diagnostics_enabled and self.diagnostics_log_q_values,
        )
        self.drl_controller = RLTiltController(self.drl_policy, self.num_bs, initial_tilt_idx=0)
        assert self.async_schedule in ("sync", "async"), "async_schedule must be 'sync' or 'async'"

        # Construct diagnostics only when enabled.
        self.diagnostics_logger = None
        if self.diagnostics_enabled:
            if self.state_type == "cell_aligned":
                feature_names = cell_state_feature_names(num_valid_tiles)
            elif self.state_type == "polar_whole_neighbor":
                feature_names = state_feature_names(self.num_polar_bins, self.polar_info.region_names)
            elif self.state_type == "polar_region_neighbor":
                feature_names = polar_regional_neighbor_state_feature_names(
                    self.num_polar_bins, self.polar_info.region_names,
                    self.num_own_regions, NEAR_MID_FAR_REGION_NAMES)
            else:
                feature_names = state_feature_names(self.num_own_regions, NEAR_MID_FAR_REGION_NAMES)
            self.diagnostics_logger = DrlDiagnosticsLogger(
                self.num_bs, self.drl_action_grid_deg, self.policy_name, feature_names)

        self._interval_step_losses = []
        self._interval_last_reward = np.full(self.num_bs, np.nan)

        # Near/mid/far provider: region_aligned own-state, cell_aligned's far-neighbor
        # column, and radio_map non-anchor inference. Reward is tracked separately.
        near_mid_far_map, near_mid_far_names = build_near_mid_far_map(
            self._hotspot_near_mask, self._hotspot_mid_mask)
        self.region_info = RegionInfoProvider(self.num_bs, near_mid_far_map, near_mid_far_names)
        self.reward_tracker = CoverageRewardTracker(self.num_bs, self.num_ut)

        # Anchor selection
        # Draw location-known status per cluster using indoor/outdoor GNSS probabilities.
        # Hotspot transitions refresh the mask. Balanced modes distribute a sector-wide
        # anchor budget across occupied regions; other mobility modes keep the initial mask.
        self.anchor_selection_mode = topology_cfg.get("anchor_selection_mode", "random")
        assert self.anchor_selection_mode in ("random", "balanced", "mid_prioritized_balanced"), \
            "topology.anchor_selection_mode must be 'random', 'balanced', or 'mid_prioritized_balanced'"
        if self.anchor_selection_mode in ("balanced", "mid_prioritized_balanced"):
            assert hasattr(self.mobility, "cluster_type") and hasattr(self.mobility, "cluster_sector"), \
                f"anchor_selection_mode={self.anchor_selection_mode!r} needs HotspotDemandMobility's " \
                "cluster_type/cluster_sector"
        self._anchor_rng = np.random.default_rng(environment_seed + 2)
        self._cluster_is_indoor = cluster_is_indoor
        self.indoor_gnss_prob = indoor_gnss_prob
        self.outdoor_gnss_prob = outdoor_gnss_prob
        self._redraw_location_reporting_mask()
        # Choose whether unknown regions are excluded or inferred from the radio map.
        self.non_anchor_region_handling = drl_cfg.get("non_anchor_region_handling", "exclude")
        assert self.non_anchor_region_handling in ("exclude", "radio_map"), \
            "non_anchor_region_handling must be 'exclude' or 'radio_map'"
        # The radio-map classifier only resolves near/far (never an azimuthal position), but
        # polar providers index by (radial, azimuthal) bin -- feeding its near/mid/far=0/1/2
        # override into that space silently lands mid/far UEs in near's OTHER azimuthal bins.
        # See classify_non_anchor_regions and RegionInfoProvider.accumulate's region_idx_override.
        assert not (self.non_anchor_region_handling == "radio_map" and self.polar_info is not None), \
            "non_anchor_region_handling='radio_map' is incompatible with a polar state_type " \
            f"({self.state_type!r}) -- the radio map has no azimuthal resolution to offer it"

        # DRL rewards use immediate pre/post-decision measurements on the same
        # channel snapshot. Adaptive Legacy scores before updating its tilt.
        logger.info("SimulationEngine constructed: num_bs=%d num_ut=%d num_tilt_control_intervals=%d "
                   "policy_name=%s state_type=%s async_schedule=%s", self.num_bs, self.num_ut,
                   self.num_tilt_control_intervals, self.policy_name, self.state_type, self.async_schedule)

    def _calibrate_hotspot_region_lut(self) -> None:
        """Calibrate shared near/mid masks for UE placement and regional observations.

        Called before mobility construction. region_definition_method selects
        radial-distance or fixed-reference-SINR calibration.
        """
        if self.region_definition_method == "radial":
            near_mask, mid_mask = self._hotspot_region_lut_radial()
        else:
            near_mask, mid_mask = self._hotspot_region_lut_sinr()
        self.topology.set_hotspot_region_lut(near_mask, mid_mask)
        self._hotspot_near_mask = near_mask
        self._hotspot_mid_mask = mid_mask

    def _hotspot_region_lut_radial(self) -> tuple:
        """Classify grid cells using radial distances and the configured cutoffs.

        Sector grids are rotationally equivalent, so the lookup uses sector 0.
        No channel measurement is needed.

        :output: (near_mask, mid_mask), each [grid_n, grid_n] bool.
        """
        topo = self.topology
        n = self.grid_n
        bs_xy0, _, _ = topo.sector_basis(0)
        dist0 = np.linalg.norm(self.grid_points[0] - bs_xy0[None, :], axis=-1).reshape(n, n)
        excluded = dist0 < float(topo.min_bs_ut_dist)

        num_candidates = int((~excluded).sum())
        near_mask = (~excluded) & (dist0 < _HOTSPOT_NEAR_DIST_M)
        mid_mask = (~excluded) & (dist0 >= _HOTSPOT_NEAR_DIST_M) & (dist0 < _HOTSPOT_FAR_DIST_M)
        far_count = num_candidates - int(near_mask.sum()) - int(mid_mask.sum())
        logger.info("hotspot region LUT calibrated: n=%d near=%d mid=%d far=%d excluded=%d (radial, "
                   "%.0f/%.0f m cuts)", n, int(near_mask.sum()), int(mid_mask.sum()), far_count,
                   int(excluded.sum()), _HOTSPOT_NEAR_DIST_M, _HOTSPOT_FAR_DIST_M)
        return near_mask, mid_mask

    def _calibrate_polar_lut(self, num_azimuthal: int) -> tuple:
        """Build polar observation bins from radial bands and equal angular divisions.

        Uses sector 0's rotated-equivalent grid and the radial cutoffs regardless
        of region_definition_method. This lookup affects observations, not placement.

        :output: (cell_to_polar_bin [grid_n*grid_n], bin_names), with
            3*num_azimuthal bins ordered near, mid, far, then azimuth.
        """
        topo = self.topology
        bs_xy0, e1, e2 = topo.sector_basis(0)
        xy = self.grid_points[0]  # [grid_n*grid_n, 2], already flat
        dist0 = np.linalg.norm(xy - bs_xy0[None, :], axis=-1)
        excluded = dist0 < float(topo.min_bs_ut_dist)
        # Assign excluded inner cells to the far band, matching the radial lookup.
        radial_idx = np.where((~excluded) & (dist0 < _HOTSPOT_NEAR_DIST_M), 0,
                              np.where((~excluded) & (dist0 < _HOTSPOT_FAR_DIST_M), 1, 2))

        boresight = e1 + e2
        boresight = boresight / np.linalg.norm(boresight)
        half_angle = np.arccos(np.clip(np.dot(e1, boresight) / np.linalg.norm(e1), -1.0, 1.0))
        d = xy - bs_xy0[None, :]
        point_angle = np.arctan2(d[:, 1], d[:, 0])
        boresight_angle = np.arctan2(boresight[1], boresight[0])
        rel = np.arctan2(np.sin(point_angle - boresight_angle), np.cos(point_angle - boresight_angle))
        frac = np.clip(rel / half_angle, -1.0, 1.0)  # [-1, 1] across the wedge
        azimuthal_idx = np.clip(((frac + 1.0) / 2.0 * num_azimuthal).astype(int), 0, num_azimuthal - 1)

        cell_to_polar_bin = radial_idx * num_azimuthal + azimuthal_idx
        radial_names = ("near", "mid", "far")
        bin_names = tuple(f"{r}_a{a}" for r in radial_names for a in range(num_azimuthal))
        counts = np.bincount(cell_to_polar_bin, minlength=3 * num_azimuthal)
        logger.info("polar LUT calibrated: n=%d num_azimuthal=%d bins=%d counts=%s excluded=%d",
                   self.grid_n, num_azimuthal, 3 * num_azimuthal, counts.tolist(), int(excluded.sum()))
        return cell_to_polar_bin, bin_names

    def _redraw_location_reporting_mask(self) -> None:
        """Refresh per-UE anchor status from current clusters.

        Called at initialization and after hotspot transitions.
        """
        member_group_idx_np = self.mobility.member_group_idx.detach().cpu().numpy()
        group_ids = np.unique(member_group_idx_np)
        num_clusters = len(group_ids)
        cluster_gnss_prob = np.where(self._cluster_is_indoor, self.indoor_gnss_prob, self.outdoor_gnss_prob)

        if self.anchor_selection_mode in ("balanced", "mid_prioritized_balanced"):
            cluster_sector = self.mobility.cluster_sector
            cluster_type = self.mobility.cluster_type
            cluster_is_anchor = np.zeros(num_clusters, dtype=bool)
            for s in range(self.num_bs):
                region_idx = {rt: np.where((cluster_sector == s) & (cluster_type == rt))[0]
                             for rt in ("near", "mid", "far")}
                total_clusters_s = sum(idx.size for idx in region_idx.values())
                if total_clusters_s == 0:
                    continue
                p = float(np.mean(cluster_gnss_prob[np.concatenate(list(region_idx.values()))]))
                # Allocate a sector-wide anchor budget, then spread it across regions
                # with remaining capacity, favoring those with fewer anchors.
                target_total = 0 if p <= 0.0 else min(total_clusters_s, max(1, int(round(p * total_clusters_s))))
                k = {rt: 0 for rt in region_idx}
                regions_to_fill = dict(region_idx)
                if self.anchor_selection_mode == "mid_prioritized_balanced":
                    # Allocate mid-region anchors first, within the same sector-wide budget.
                    k["mid"] = min(region_idx["mid"].size, target_total)
                    target_total -= k["mid"]
                    regions_to_fill = {"near": region_idx["near"], "far": region_idx["far"]}
                remaining = target_total
                while remaining > 0:
                    candidates = [rt for rt, idx in regions_to_fill.items() if k[rt] < idx.size]
                    if not candidates:
                        break
                    min_k = min(k[rt] for rt in candidates)
                    tied = [rt for rt in candidates if k[rt] == min_k]
                    # Break ties randomly to avoid consistently favoring one region.
                    rt = tied[int(self._anchor_rng.integers(len(tied)))] if len(tied) > 1 else tied[0]
                    k[rt] += 1
                    remaining -= 1
                for region_type, idx in region_idx.items():
                    if k[region_type] > 0:
                        chosen = self._anchor_rng.choice(idx, size=k[region_type], replace=False)
                        cluster_is_anchor[chosen] = True
        else:
            cluster_is_anchor = self._anchor_rng.random(num_clusters) < cluster_gnss_prob

        location_reporting_mask = np.zeros(self.num_ut, dtype=bool)
        for gi, group_id in enumerate(group_ids):
            location_reporting_mask[member_group_idx_np == group_id] = cluster_is_anchor[gi]
        self.location_reporting_mask = location_reporting_mask
        logger.debug("_redraw_location_reporting_mask: mode=%s anchor_clusters=%d/%d anchor_ue_frac=%.3f",
                    self.anchor_selection_mode, int(cluster_is_anchor.sum()), num_clusters,
                    float(location_reporting_mask.mean()))

    def _hotspot_region_lut_sinr(self) -> tuple:
        """Calibrate regions from a fixed-reference SINR measurement.

        Use a separate channel with forced LOS, no shadow fading, outdoor UEs,
        and 9-degree sector tilts. Classify near above 5 dB, mid from 0 to 5 dB,
        and far below 0 dB. Reuse the KPI manager without changing the live channel.

        :output: (near_mask, mid_mask), each [grid_n, grid_n] bool.
        """
        REFERENCE_TILT_DEG = 9.0
        NEAR_SINR_DB, MID_SINR_DB = 5.0, 0.0

        topo = self.topology
        n = self.grid_n
        calib_channel_model = self._channel_model_cls(**{
            **self._channel_model_kwargs, "enable_shadow_fading": False})
        calib_large_scale_channel = LargeScaleChannel(calib_channel_model)

        # Query sector 0's grid while retaining interference from all sectors.
        # This limits the size of Sionna's quadratic spatial-correlation matrices.
        xy = self.grid_points[0].reshape(-1, 2)
        num_virtual = xy.shape[0]
        z = np.full((num_virtual, 1), self.ut_height)
        virtual_loc = torch.tensor(np.concatenate([xy, z], axis=1),
                                   dtype=topo.bs_loc.dtype, device=topo.bs_loc.device).unsqueeze(0)
        bs_virtual_loc = topo.mirror_bs_loc(virtual_loc)
        zeros = torch.zeros(1, num_virtual, 3, dtype=topo.bs_loc.dtype, device=topo.bs_loc.device)
        in_state = torch.zeros(1, num_virtual, dtype=torch.bool, device=topo.bs_loc.device)  # all outdoor
        calib_channel_model.set_topology(virtual_loc, topo.bs_loc, zeros, topo.bs_orientations,
                                         zeros, in_state, True, bs_virtual_loc)  # True: forced LOS
        state = calib_large_scale_channel.generate_state()

        tilt_vec = np.full(self.num_bs, REFERENCE_TILT_DEG)
        power_w = self.kpi_manager.resolve_power_at_tilt(state, tilt_vec)[0]
        kpis = self.kpi_manager.compute_ue_kpis(power_w[None, :, :])
        sinr_db = kpis["sinr_db"][0].reshape(n, n)  # Sector 0 grid values

        bs_xy0, _, _ = topo.sector_basis(0)
        dist0 = np.linalg.norm(self.grid_points[0] - bs_xy0[None, :], axis=-1).reshape(n, n)
        excluded = dist0 < float(topo.min_bs_ut_dist)
        num_candidates = int((~excluded).sum())
        near_mask = (~excluded) & (sinr_db > NEAR_SINR_DB)
        mid_mask = (~excluded) & (sinr_db > MID_SINR_DB) & (sinr_db <= NEAR_SINR_DB)
        far_count = num_candidates - int(near_mask.sum()) - int(mid_mask.sum())
        logger.info("hotspot region LUT calibrated: n=%d near=%d mid=%d far=%d excluded=%d (SINR-based, "
                   "tilt=%.1f deg, %.0f/%.0f dB cuts)", n, int(near_mask.sum()), int(mid_mask.sum()),
                   far_count, int(excluded.sum()), REFERENCE_TILT_DEG, NEAR_SINR_DB, MID_SINR_DB)
        return near_mask, mid_mask

    def _oracle_single_sector_step(self, power_table: np.ndarray, current_tilt_idx: np.ndarray,
                                   sector: int, threshold_db: float, rsrp_threshold_dbm: float = None):
        """Sweep one sector's tilt while holding all other sectors fixed.

        :param power_table: [num_tilts, batch, num_sectors, num_ue] received powers
            for the interval's fixed channel snapshot.
        :param current_tilt_idx: [num_sectors] current assignment in the sweep grid.
        :output: (best_tilt_idx, coverage_per_candidate [num_tilts]).
        """
        num_tilts = power_table.shape[0]
        coverage_per_candidate = np.empty(num_tilts)
        trial = np.asarray(current_tilt_idx, dtype=int).copy()
        for t in range(num_tilts):
            trial[sector] = t
            coverage_per_candidate[t] = self.kpi_manager.compute_ue_kpis(
                power_table, trial, threshold_db, rsrp_threshold_dbm)["coverage"]
        best_tilt_idx = int(np.argmax(coverage_per_candidate))
        return best_tilt_idx, coverage_per_candidate

    def _measure_and_pool(self, state, sector_idx, cell_idx, live_tilt_deg, closes) -> tuple:
        """Resolve power and collect state features, coverage, and reward at live_tilt_deg.

        Returns near/mid/far own-region features (occupancy, SINR p25/50/75), the
        far-region neighbor aggregate (occupancy, SINR p50; this is what every
        state type's neighbor features read, including cell_aligned's and polar's --
        there's no need for a separate per-state neighbor computation, since they're
        all the same near/mid/far classification), reward, state_ready, the raw
        total covered count, two tile-state outputs, and four polar-state outputs.
        Inactive optional providers return None entries. Capture the raw count
        before counters reset so delta rewards can compare pre/post-decision
        measurements.

        Each call completes an accumulate/compute cycle; drl_process_turn calls it
        before and after applying an action.
        """
        power_w = self.kpi_manager.resolve_power_at_tilt(state, live_tilt_deg)[0]

        # Per-UE SINR only -- coverage/reward are geographic-grid-based, not served-sector-based.
        kpis = self.kpi_manager.compute_ue_kpis(power_w[None, :, :])
        sinr_db = kpis["sinr_db"][0]
        rsrp_db = kpis["rsrp_dbm"][0]
        covered_ue = sinr_db > self.coverage_threshold_db
        if self.rsrp_threshold_dbm is not None:
            covered_ue = covered_ue & (kpis["rsrp_dbm"][0] > self.rsrp_threshold_dbm)

        # Apply the configured region inclusion/inference rule to state features.
        # Coverage reward remains independent of the anchor mask.
        own_region_mask, region_idx_override = None, None
        if self.non_anchor_region_handling == "exclude":
            own_region_mask = self.location_reporting_mask
        elif self.non_anchor_region_handling == "radio_map":
            # Row 0 is representative: the near/mid/far map is shared across sectors.
            region_idx_override = classify_non_anchor_regions(
                sector_idx, cell_idx, rsrp_db, sinr_db, self.location_reporting_mask,
                self.region_info.cell_to_region[0], self.region_info.region_names, self.num_bs)

        self.region_info.accumulate(sector_idx, cell_idx, sinr_db,
                                    inclusion_mask=own_region_mask, region_idx_override=region_idx_override)
        self.reward_tracker.accumulate(sector_idx, covered_ue)
        covered_count_total = float(self.reward_tracker.sector_covered_count.sum())

        own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75 = self.region_info.compute()
        far_idx = self.region_info.region_names.index("far")
        all_occupancy, all_sinr_p50 = own_occupancy[:, far_idx], own_sinr_p50[:, far_idx]
        reward = self.reward_tracker.compute(closes)
        state_ready = np.ones(self.num_bs, dtype=bool)

        tile_result = (None, None)
        if self.tile_info is not None:
            # Inferred regions can feed the far-neighbor aggregate (above), but not fine-tile
            # features. Keep own-tile features restricted to location-known UEs.
            tile_own_mask = self.location_reporting_mask if region_idx_override is not None \
                else own_region_mask
            self.tile_info.accumulate(sector_idx, cell_idx, sinr_db, inclusion_mask=tile_own_mask)
            tile_own_occupancy, _, tile_own_sinr_p50, _ = self.tile_info.compute()
            tile_result = (tile_own_occupancy, tile_own_sinr_p50)

        polar_result = (None, None, None, None)
        if self.polar_info is not None:
            self.polar_info.accumulate(sector_idx, cell_idx, sinr_db,
                                       inclusion_mask=own_region_mask, region_idx_override=region_idx_override)
            polar_result = self.polar_info.compute()

        return (own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75, all_occupancy, all_sinr_p50,
               reward, state_ready, covered_count_total, *tile_result, *polar_result)

    def _build_state_observations(self, tilt_norm, own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75,
                                  all_occupancy, all_sinr_p50, tile_own_occupancy, tile_own_sinr_p50,
                                  polar_own_occupancy, polar_own_sinr_p25,
                                  polar_own_sinr_p50, polar_own_sinr_p75) -> np.ndarray:
        """Build the selected observation layout from one measurement's provider outputs.

        all_occupancy/all_sinr_p50 (the near/mid/far far column) serve as the neighbor
        aggregate for every state type, including cell_aligned and polar_whole_neighbor --
        it's the same near/mid/far classification regardless of which own-features are used.
        """
        if self.state_type == "cell_aligned":
            return compute_cell_state(
                own_tilt_norm=tilt_norm, own_occupancy=tile_own_occupancy, own_sinr_p50=tile_own_sinr_p50,
                all_occupancy=all_occupancy, all_sinr_p50=all_sinr_p50,
                neighbor_ids=self.topology.neighbor_ids,
            )
        if self.state_type == "polar_whole_neighbor":
            # Reuse the regional layout with polar own-features and coarse neighbor aggregates.
            return compute_region_state(
                own_tilt_norm=tilt_norm, own_occupancy=polar_own_occupancy,
                own_sinr_p25=polar_own_sinr_p25, own_sinr_p50=polar_own_sinr_p50, own_sinr_p75=polar_own_sinr_p75,
                all_occupancy=all_occupancy, all_sinr_p50=all_sinr_p50,
                neighbor_ids=self.topology.neighbor_ids,
            )
        if self.state_type == "polar_region_neighbor":
            # Combine own polar bins with each neighbor's near/mid/far features.
            return compute_polar_regional_neighbor_state(
                own_tilt_norm=tilt_norm, own_occupancy=polar_own_occupancy,
                own_sinr_p25=polar_own_sinr_p25, own_sinr_p50=polar_own_sinr_p50, own_sinr_p75=polar_own_sinr_p75,
                neighbor_region_occupancy=own_occupancy, neighbor_region_sinr_p50=own_sinr_p50,
                neighbor_ids=self.topology.neighbor_ids,
            )
        return compute_region_state(
            own_tilt_norm=tilt_norm, own_occupancy=own_occupancy,
            own_sinr_p25=own_sinr_p25, own_sinr_p50=own_sinr_p50, own_sinr_p75=own_sinr_p75,
            all_occupancy=all_occupancy, all_sinr_p50=all_sinr_p50,
            neighbor_ids=self.topology.neighbor_ids,
        )

    def drl_process_turn(self, state, sector_idx, cell_idx, closes, live_tilt_deg, training: bool = True,
                        power_table: np.ndarray = None):
        """Decide, apply, and learn from one immediate pre/post-measurement transition.

        :param state: fixed LargeScaleState shared by every turn in this interval.
        :param sector_idx, cell_idx: [num_ue] fixed geographic grid assignments.
        :param closes: [num_bs] bool; all sectors for sync or one sector for async.
        :param live_tilt_deg: [num_bs] tilt angles, updated in place for closing sectors.
        :param training: forwarded to the controller's decide() and learn().
        :param power_table: optional [num_tilts, batch, num_sectors, num_ue] array
            for diagnostic oracle comparisons.
        """
        logger.function("drl_process_turn start: closes=%d", int(closes.sum()))

        # Pre-decision measurement
        (own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75,
         all_occupancy, all_sinr_p50, _pre_reward, pre_state_ready, pre_covered_total,
         tile_own_occupancy, tile_own_sinr_p50,
         polar_own_occupancy, polar_own_sinr_p25, polar_own_sinr_p50, polar_own_sinr_p75) = (
            self._measure_and_pool(state, sector_idx, cell_idx, live_tilt_deg, closes))
        pre_tilt_norm = (live_tilt_deg - self.tilt_deg_min) / (self.tilt_deg_max - self.tilt_deg_min)
        pre_observations = self._build_state_observations(
            pre_tilt_norm, own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75, all_occupancy, all_sinr_p50,
            tile_own_occupancy, tile_own_sinr_p50,
            polar_own_occupancy, polar_own_sinr_p25, polar_own_sinr_p50, polar_own_sinr_p75)
        logger.debug("drl_process_turn: pre-decision observation shape=%s", pre_observations.shape)

        # Save the pre-decision tilt assignment for diagnostics and oracle comparisons.
        diag_pending = None
        if self.diagnostics_logger is not None:
            diag_pending = {}
            for s in np.where(closes)[0]:
                oracle_action_idx, oracle_coverage_per_candidate = None, None
                if power_table is not None and self.diagnostics_log_oracle_comparison:
                    oracle_action_idx, oracle_coverage_per_candidate = self._oracle_single_sector_step(
                        power_table, self.drl_controller.tilt_idx, s, self.coverage_threshold_db,
                        self.rsrp_threshold_dbm)
                diag_pending[s] = dict(
                    tilt_before_deg=float(live_tilt_deg[s]),
                    action_before_idx=int(self.drl_controller.tilt_idx[s]),
                    oracle_action_idx=oracle_action_idx,
                    oracle_coverage_per_candidate=oracle_coverage_per_candidate,
                )

        # Action selection and immediate application
        self.drl_controller.decide(pre_observations, training=training, has_data=pre_state_ready, schedule=closes)
        for s in np.where(closes)[0]:
            live_tilt_deg[s] = self.drl_action_grid_deg[self.drl_controller.tilt_idx[s]]

        # Post-decision measurement
        (own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75,
         all_occupancy, all_sinr_p50, reward_per_sector, post_state_ready, post_covered_total,
         tile_own_occupancy, tile_own_sinr_p50,
         polar_own_occupancy, polar_own_sinr_p25, polar_own_sinr_p50, polar_own_sinr_p75) = (
            self._measure_and_pool(state, sector_idx, cell_idx, live_tilt_deg, closes))
        if self.reward_type == "delta_covered":
            # Use the raw coverage-count change while preserving the missing-data mask.
            delta_covered = post_covered_total - pre_covered_total
            reward_per_sector = np.where(np.isnan(reward_per_sector), np.nan, delta_covered)
        # Only real training data once reward AND state are both defined (see CoverageRewardTracker.compute).
        has_data = ~np.isnan(reward_per_sector) & post_state_ready
        reward = compute_reward(self.reward_type, reward_per_sector)
        self._interval_last_reward[closes] = reward[closes]
        post_tilt_norm = (live_tilt_deg - self.tilt_deg_min) / (self.tilt_deg_max - self.tilt_deg_min)
        post_observations = self._build_state_observations(
            post_tilt_norm, own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75, all_occupancy, all_sinr_p50,
            tile_own_occupancy, tile_own_sinr_p50,
            polar_own_occupancy, polar_own_sinr_p25, polar_own_sinr_p50, polar_own_sinr_p75)
        logger.debug("drl_process_turn: post-decision observation shape=%s", post_observations.shape)

        # Learn from the action and pre-decision observation cached by decide().
        losses_before = len(self.drl_policy.step_losses)
        self.drl_controller.learn(post_observations, reward, training=training, has_data=has_data, schedule=closes)
        if len(self.drl_policy.step_losses) > losses_before:
            self._interval_step_losses.extend(self.drl_policy.step_losses[losses_before:])

        if diag_pending is not None:
            new_losses = self.drl_policy.step_losses[losses_before:]
            new_loss_sectors = self.drl_policy.step_loss_sectors[losses_before:]
            for s, pending in diag_pending.items():
                sector_losses = [loss for loss, sec in zip(new_losses, new_loss_sectors) if sec == s]
                decision_info = self.drl_policy.last_decision_info.get(s)
                self.diagnostics_logger.log_decision(
                    sector=s, training=training, state=pre_observations[s],
                    tilt_before_deg=pending["tilt_before_deg"],
                    action_before_idx=pending["action_before_idx"],
                    action_idx=int(self.drl_controller.tilt_idx[s]),
                    tilt_after_deg=float(self.drl_action_grid_deg[self.drl_controller.tilt_idx[s]]),
                    reward=(reward[s] if has_data[s] else None), has_data=bool(has_data[s]),
                    next_state=post_observations[s],
                    decision_info=decision_info,
                    oracle_action_idx=pending["oracle_action_idx"],
                    oracle_coverage_per_candidate=pending["oracle_coverage_per_candidate"],
                    td_losses=sector_losses,
                )
        logger.function("drl_process_turn end")

    def step_environment(self, is_last_interval):
        """Draw channel state at current UE positions, then advance mobility.

        Refresh anchors before measurement when the preceding mobility step changed
        clusters, keeping masks aligned with measured positions. Skip mobility
        advancement after the final interval.

        :output: LargeScaleState for the current interval.
        """
        logger.function("step_environment start: is_last_interval=%s", is_last_interval)
        if getattr(self.mobility, "transitioned_this_step", False):
            self._redraw_location_reporting_mask()

        ut_loc = self.mobility.ut_loc.unsqueeze(0)  # [1, num_ut, 3]
        bs_virtual_loc = self.topology.mirror_bs_loc(ut_loc)

        self.channel_model.set_topology(
            ut_loc, self.topology.bs_loc, self.ut_orientations, self.topology.bs_orientations,
            self.ut_velocities, self.in_state, self.force_los, bs_virtual_loc,
        )
        if self.los_state_persistence is not None:
            self.los_state_persistence.apply(
                self.channel_model, self.mobility.member_group_idx.detach().cpu().numpy(),
                self.mobility.ref_xy.detach().cpu().numpy())
        state = self.large_scale_channel.generate_state()

        if not is_last_interval:
            self.mobility.step()

        logger.function("step_environment end")
        return state

    def _compute_ue_kpis_tracked(self, name: str, power_w, **kwargs) -> dict:
        """Compute KPIs using the algorithm's persistent handover history.

        :param name: "adaptive_legacy" or "drl".
        :param power_w, kwargs: forwarded to compute_ue_kpis().

        With max_rsrp, no attachment history is used.
        """
        if self.ho_mode == "a3_hysteresis":
            kwargs = dict(kwargs, previous_serving_idx=self._serving_idx[name],
                          hysteresis_db=self.a3_hysteresis_db)
        kpis = self.kpi_manager.compute_ue_kpis(power_w, **kwargs)
        if self.ho_mode == "a3_hysteresis":
            self._serving_idx[name] = kpis["serving_idx"]
        return kpis

    def execute_algorithms(self, measurement, interval, drl_tilt_deg_this_interval):
        """Score the active algorithm(s) and record results for the interval.

        DRL uses drl_tilt_deg_this_interval; Adaptive Legacy scores before updating.
        Skips whichever algorithm self.run_algorithms excludes.
        """
        logger.function("execute_algorithms start: interval=%d", interval)
        ut_loc = measurement["ut_loc"]

        if self.run_algorithms != "drl":
            # Adaptive Legacy: score at the tilt already in effect, THEN update
            adaptive_power_w = measurement["adaptive_power_w"]
            self.adaptive_legacy_tilt_deg_history[interval] = self.adaptive_legacy_controller.tilt_deg.copy()
            adaptive_kpis = self._compute_ue_kpis_tracked(
                "adaptive_legacy", adaptive_power_w[None, :, :], threshold_db=self.coverage_threshold_db,
                rsrp_threshold_dbm=self.rsrp_threshold_dbm,
                ut_loc=ut_loc[None, :, :], edge_percentile=self.adaptive_legacy_edge_percentile,
                distance_threshold_m=self.distance_threshold_m,
                overlap_margin_db=self.adaptive_legacy_overlap_margin_db,
            )
            self.coverage_adaptive_legacy[interval] = adaptive_kpis["coverage"]
            self.sinr_percentiles_adaptive_legacy[:, interval] = np.percentile(adaptive_kpis["sinr_db"],
                                                                               self.sinr_percentiles)
            adaptive_has_data = ~(np.isnan(adaptive_kpis["overshoot"]) | np.isnan(adaptive_kpis["per_sector_coverage"]))
            self.adaptive_legacy_controller.update(adaptive_kpis["overshoot"], adaptive_kpis["per_sector_coverage"],
                                                   has_data=adaptive_has_data)
            logger.debug("execute_algorithms: adaptive_legacy coverage=%.4f", adaptive_kpis["coverage"])

        if self.run_algorithms != "adaptive_legacy":
            # DRL
            drl_power_w = measurement["drl_power_w"]
            self.drl_tilt_deg_history[interval] = drl_tilt_deg_this_interval
            drl_kpis = self._compute_ue_kpis_tracked(
                "drl", drl_power_w[None, :, :], threshold_db=self.coverage_threshold_db,
                rsrp_threshold_dbm=self.rsrp_threshold_dbm,
                ut_loc=ut_loc[None, :, :],
                distance_threshold_m=self.distance_threshold_m,
                overlap_margin_db=self.adaptive_legacy_overlap_margin_db,
            )
            self.coverage_drl[interval] = drl_kpis["coverage"]
            self.sinr_percentiles_drl[:, interval] = np.percentile(drl_kpis["sinr_db"], self.sinr_percentiles)
            self.drl_overshoot_history[interval] = drl_kpis["overshoot"]
            logger.debug("execute_algorithms: drl coverage=%.4f", drl_kpis["coverage"])

            # The real reward each sector actually trained on this interval
            self.drl_reward_history[interval] = self._interval_last_reward
            self._interval_last_reward = np.full(self.num_bs, np.nan)

            if self._interval_step_losses:
                self.drl_loss_per_interval[interval] = np.mean(self._interval_step_losses)
            self._interval_step_losses = []
        logger.function("execute_algorithms end")

    def run_simulation(self, live_plot=None, checkpoint_path=None, checkpoint_every: int = 1) -> dict:
        """Run environment updates, DRL decisions, and per-interval scoring.

        :param live_plot: optional LiveMetricsPlot updated each interval.
        :param checkpoint_path: optional path overwritten with result arrays every
            checkpoint_every intervals.
        """
        logger.function("run_simulation start: num_tilt_control_intervals=%d", self.num_tilt_control_intervals)

        # For each tilt control interval
        for interval in range(self.num_tilt_control_intervals):
            is_last_interval = interval == self.num_tilt_control_intervals - 1

            self.position_history[interval] = self.mobility.ut_loc.detach().cpu().numpy().copy()
            if self.has_clusters:
                self.ref_xy_history[interval] = self.mobility.ref_xy.detach().cpu().numpy().copy()
            ut_loc_this_interval = self.mobility.ut_loc.detach().cpu().numpy().copy()

            # Draw this interval's single measurement.
            state = self.step_environment(is_last_interval)
            sector_idx, cell_idx = self.topology.assign_to_sector_rhombus_grid(ut_loc_this_interval[:, :2])

            # Build the candidate-power table once per interval when oracle diagnostics are
            # enabled.
            power_table = (self.kpi_manager.compute_tilt_sector_ue_rx_power(state, self.downtilt_sweep_deg)
                          if self.diagnostics_enabled and self.diagnostics_log_oracle_comparison
                          else None)

            if self.diagnostics_logger is not None:
                self.diagnostics_logger.start_interval(interval)

            # Update the live tilt vector through this interval's DRL decisions,
            # then record and score the resulting assignment.
            live_tilt_deg = tilt_idx_to_deg(self.drl_controller.tilt_idx, self.drl_action_grid_deg)
            if self.run_algorithms != "adaptive_legacy":
                if self.async_schedule == "sync":
                    # One turn, whole network at once.
                    closes = np.ones(self.num_bs, dtype=bool)
                    self.drl_process_turn(state, sector_idx, cell_idx, closes, live_tilt_deg,
                                          training=True, power_table=power_table)
                else:
                    # Gauss-Seidel: sequential per-sector turns, tilt propagates within the interval.
                    for s in range(self.num_bs):
                        closes = np.zeros(self.num_bs, dtype=bool)
                        closes[s] = True
                        self.drl_process_turn(state, sector_idx, cell_idx, closes, live_tilt_deg,
                                              training=True, power_table=power_table)
            drl_tilt_deg_this_interval = live_tilt_deg

            # Score the active algorithm(s), DRL at drl_tilt_deg_this_interval (see execute_algorithms).
            measurement = {"ut_loc": ut_loc_this_interval}
            if self.run_algorithms != "drl":
                measurement["adaptive_power_w"] = self.kpi_manager.resolve_power_at_tilt(
                    state, self.adaptive_legacy_controller.tilt_deg)[0]
            if self.run_algorithms != "adaptive_legacy":
                measurement["drl_power_w"] = self.kpi_manager.resolve_power_at_tilt(
                    state, drl_tilt_deg_this_interval)[0]

            # Execute and evaluate algorithms
            self.execute_algorithms(measurement, interval, drl_tilt_deg_this_interval)

            # Live reward/loss plot
            if live_plot is not None and self.run_algorithms != "adaptive_legacy":
                live_plot.update(interval, self.drl_reward_history[interval], self.drl_loss_per_interval[interval])

            # Log results
            if interval % 10 == 0 or is_last_interval:
                fields = []
                if self.run_algorithms != "drl":
                    fields.append(f"adaptive_legacy={self.coverage_adaptive_legacy[interval]:.3f}")
                if self.run_algorithms != "adaptive_legacy":
                    fields.append(f"drl={self.coverage_drl[interval]:.3f}")
                logger.info(f"interval {interval:3d}/{self.num_tilt_control_intervals - 1}: " + ", ".join(fields))

            if checkpoint_path is not None and (interval % checkpoint_every == 0 or is_last_interval):
                self._save_checkpoint(checkpoint_path)

        logger.function("run_simulation end")
        return self._collect_results()

    def _collect_results(self) -> dict:
        """Return recorded results for the active algorithm, for final output or checkpoints."""
        results = {"position_history": self.position_history, "ref_xy_history": self.ref_xy_history}
        if self.run_algorithms == "adaptive_legacy":
            results.update(
                coverage_adaptive_legacy=self.coverage_adaptive_legacy,
                sinr_percentiles_adaptive_legacy=self.sinr_percentiles_adaptive_legacy,
                adaptive_legacy_tilt_deg_history=self.adaptive_legacy_tilt_deg_history,
            )
        else:
            results.update(
                coverage_drl=self.coverage_drl,
                sinr_percentiles_drl=self.sinr_percentiles_drl,
                drl_tilt_deg_history=self.drl_tilt_deg_history,
                drl_reward_history=self.drl_reward_history,
                drl_overshoot_history=self.drl_overshoot_history,
                drl_loss_per_interval=self.drl_loss_per_interval,
                drl_policy=self.drl_policy,
            )
        return results

    def _save_checkpoint(self, path) -> None:
        """Save recorded result arrays to path, excluding the policy object."""
        arrays = {k: v for k, v in self._collect_results().items() if isinstance(v, np.ndarray)}
        np.savez(path, **arrays)
        logger.debug("_save_checkpoint: wrote %d arrays to %s", len(arrays), path)
