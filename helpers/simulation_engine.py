"""Configure and run Adaptive Legacy and DRL tilt-control comparisons.

Each interval uses one mobility snapshot and channel draw. DRL decisions
resolve power before and after applying actions to that shared snapshot.
Synchronous scheduling updates all sectors together; asynchronous scheduling
updates sectors sequentially so later decisions see earlier tilt changes.

SimulationEngine owns topology, mobility, channel state, controllers, and
result histories. KpiManager computes radio metrics from state and tilts.
"""

import contextlib
import os

import numpy as np
import torch

from sionna.phy.channel.tr38901 import Antenna, AntennaArray, RMa, UMa, UMi
from sionna.phy.channel.utils import set_3gpp_scenario_parameters
from sionna.phy import config as sionna_config
from sionna.phy.constants import BOLTZMANN_CONSTANT

from drl.clb import ClbTiltController
from drl.diagnostics import DrlDiagnosticsLogger
from drl.factory import create_policy
from drl.interface import cell_state_feature_names, compute_cell_state, compute_measurement_only_state, \
    compute_region_state, compute_reward, measurement_only_state_feature_names, num_features_for, \
    state_feature_names, tilt_idx_to_deg
from .topology.cellular_topology import CellularTopology
from .channel.channel_state import LargeScaleChannel, LargeScaleState, LosStatePersistence
from .antenna.electrical_downtilt import ElectricalDowntilt
from .measurement.kpi_manager import KpiManager
from .radio_map.radio_map import VirtualGridRadioMap, build_radio_map
from .channel.environment_table import build_environment_table
from .radio_map.non_anchor_inference import bayesian_region_weights, gmm_region_weights, mahalanobis_region_weights
from .topology.mobility import HotspotDemandMobility
from .measurement.region_info_provider import (
    CoverageRewardTracker, NEAR_MID_FAR_REGION_NAMES, RegionInfoProvider,
    build_near_mid_far_map, build_single_region_map, build_tile_map, classify_non_anchor_regions,
)
from .control.tilt_controller import AdaptiveLegacyTiltController, RLTiltController
from .utils import get_logger, tilt_grid

logger = get_logger(__name__)

_SCENARIO_CHANNEL_MODEL = {"umi": UMi, "uma": UMa, "rma": RMa}

# Radial near/mid/far cutoffs [m], overridden by scenario settings.
# Used to calibrate hotspot regions.
_HOTSPOT_NEAR_DIST_M = 150.0
_HOTSPOT_FAR_DIST_M = 250.0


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
        assert self.region_definition_method == "radial", \
            f"region_definition_method={self.region_definition_method!r}: only 'radial' is supported (sector blocks need radial cuts)"
        self.hotspot_near_dist_m = topology_cfg.get("hotspot_near_dist_m", _HOTSPOT_NEAR_DIST_M)
        self.hotspot_far_dist_m = topology_cfg.get("hotspot_far_dist_m", _HOTSPOT_FAR_DIST_M)
        assert self.hotspot_near_dist_m < self.hotspot_far_dist_m, \
            "topology.hotspot_near_dist_m must be less than topology.hotspot_far_dist_m"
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
        self.disable_shadow_fading = bool(disable_shadow_fading)
        # Optional cluster-based LOS persistence; applied after channel topology updates.
        self.los_state_persistence = (
            LosStatePersistence() if channel_cfg.get("los_state_persistence_enabled", False) else None)
        environment_seed = simulation_cfg["environment_seed"]
        mobility_common_cfg = mobility_cfg["common"]
        num_clusters_per_sector = mobility_common_cfg["num_clusters_per_sector"]
        # Derive cluster member counts from num_ut and topology below.
        member_walk_step_m = mobility_common_cfg["member_walk_step_m"]
        # Parse mobility mode as "hotspot_demand-<submode>".
        cluster_mobility_mode = mobility_common_cfg["cluster_mobility_mode"]
        assert "-" in cluster_mobility_mode, \
            f"cluster_mobility_mode must be 'hotspot_demand-<markov|periodic>', got {cluster_mobility_mode!r}"
        mobility_family, mobility_submode = cluster_mobility_mode.split("-", 1)
        assert mobility_family == "hotspot_demand", \
            f"cluster_mobility_mode must start with 'hotspot_demand-', got {cluster_mobility_mode!r}"

        self.downtilt_sweep_deg = tilt_grid(downtilt_cfg["downtilt_sweep_start_deg"],
                                            downtilt_cfg["downtilt_sweep_end_deg"], downtilt_cfg["tilt_step_deg"])
        self.initial_tilt_deg = float(downtilt_cfg["initial_tilt_deg"])
        assert self.initial_tilt_deg in self.downtilt_sweep_deg, \
            f"downtilt.initial_tilt_deg={self.initial_tilt_deg} must be one of the sweep tilts {self.downtilt_sweep_deg.tolist()}"
        self.initial_tilt_idx = int(np.flatnonzero(self.downtilt_sweep_deg == self.initial_tilt_deg)[0])
        self.coverage_threshold_db = kpi_cfg["coverage_threshold_db"]
        self.rsrp_threshold_dbm = kpi_cfg.get("rsrp_threshold_dbm")
        self.ho_mode = kpi_cfg.get("ho_mode", "a3_hysteresis")
        assert self.ho_mode in ("max_rsrp", "a3_hysteresis"), "kpi.ho_mode must be 'max_rsrp' or 'a3_hysteresis'"
        self.a3_hysteresis_db = kpi_cfg.get("a3_hysteresis_db", 3.0)
        # DRL measurement attachment: "scoring" uses the same rule as reported coverage; "max_rsrp" attaches
        # to the strongest sector regardless of ho_mode (pre-2026-11-29 behavior).
        self.measurement_attachment = kpi_cfg.get("measurement_attachment", "scoring")
        assert self.measurement_attachment in ("scoring", "max_rsrp"), \
            "kpi.measurement_attachment must be 'scoring' or 'max_rsrp'"
        self.sinr_percentiles = kpi_cfg["sinr_percentiles"]
        self.adaptive_legacy_overlap_margin_db = adaptive_legacy_cfg["overlap_margin_db"]
        self.adaptive_legacy_edge_percentile = adaptive_legacy_cfg["edge_percentile"]
        self.adaptive_legacy_tilt_step_deg = downtilt_cfg["tilt_step_deg"]
        # Which sectors count as neighbors in the overshoot ratio.
        self.adaptive_legacy_overshoot_neighbors = adaptive_legacy_cfg["overshoot_neighbors"]
        assert self.adaptive_legacy_overshoot_neighbors in ("outer_edges", "all_sides"), \
            "adaptive_legacy.overshoot_neighbors must be 'outer_edges' or 'all_sides'"
        self.adaptive_legacy_os_threshold = adaptive_legacy_cfg["os_threshold"]
        self.adaptive_legacy_bc_threshold = adaptive_legacy_cfg["bc_threshold"]
        # Controller in the Adaptive Legacy slot: the rule, or a contextual-linear-bandit baseline.
        self.adaptive_legacy_controller_type = adaptive_legacy_cfg.get("controller", "rule")
        assert self.adaptive_legacy_controller_type in ("rule", "clb"), \
            "adaptive_legacy.controller must be 'rule' or 'clb'"
        self.clb_cfg = cfg["algorithms"].get("clb", {})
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
        self.state_include_tilt = drl_cfg.get("state_include_tilt", True)
        assert self.state_include_tilt or self.state_type in ("region_aligned", "measurement_only"), \
            "state_include_tilt=False is supported for region_aligned and measurement_only only"
        self.reward_type = drl_cfg["reward_type"]
        network_cfg = drl_cfg["network"]
        self.dqn_kwargs = {**drl_cfg["dqn"], **network_cfg}
        # Use quantization to build the action grid; do not forward it to Ppo.
        self.ppo_kwargs = {**{k: v for k, v in drl_cfg.get("ppo", {}).items() if k != "tilt_quantization_deg"},
                           **network_cfg}
        # PPO uses a separate quantization grid; DQN and random use the tilt sweep.
        self.ppo_categorical = self.policy_name == "ppo" and drl_cfg.get("ppo", {}).get("action_dist", "categorical") == "categorical"
        if self.policy_name == "ppo" and not self.ppo_categorical:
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
        self.diagnostics_out_subdir = diagnostics_cfg.get("out_subdir", "diagnostics")

        hotspot_cfg = mobility_cfg.get("hotspot", {})

        # Get scenario params
        min_bs_ut_dist, isd, bs_height, min_ut_height, max_ut_height, indoor_probability, _, _ = \
            set_3gpp_scenario_parameters(scenario)
        min_bs_ut_dist = float(topology_cfg.get("min_bs_ut_dist_m", min_bs_ut_dist))
        # Validate the configured UE height against the scenario limits.
        assert min_ut_height.item() <= ut_height <= max_ut_height.item(), (
            f"topology.ut_height={ut_height} is outside scenario {scenario!r}'s own 3GPP height range "
            f"[{min_ut_height.item()}, {max_ut_height.item()}]"
        )
        outdoor_ue_ratio_override = topology_cfg.get("outdoor_ue_ratio_override")
        outdoor_ratio = (1.0 - float(indoor_probability.item())) if outdoor_ue_ratio_override is None \
            else float(outdoor_ue_ratio_override)
        scenario_params = {
            "isd": isd,
            "bs_height": bs_height,
            "min_bs_ut_dist": min_bs_ut_dist,
        }

        # Cellular topology 
        self.topology = topology if topology is not None else \
            CellularTopology(scenario_params, num_rings=num_rings, batch_size=1,
                            azimuth_offset_deg=azimuth_offset_deg)
        self.num_bs = self.topology.num_bs
        self.ut_height = ut_height
        self.distance_threshold_m = float(self.topology.grid.cell_radius) # For overshoot and legacy controller

        # Number of total clusters in the network
        clusters_total = self.num_bs * num_clusters_per_sector
        assert num_ut >= clusters_total, (
            f"topology.num_ut ({num_ut}) must be at least num_bs * mobility.num_clusters_per_sector "
            f"({self.num_bs} * {num_clusters_per_sector} = {clusters_total}) -- every cluster needs "
            "at least 1 member.")

        # Split num_ut across all clusters as evenly as possible
        base, remainder = divmod(num_ut, clusters_total)
        num_ues_per_cluster = [base + 1] * remainder + [base] * (clusters_total - remainder) 
        self.num_ues_per_cluster = num_ues_per_cluster
        
        # Build the spatial grid before generating region-constrained waypoints.
        spatial_grid_cell_size_m = topology_cfg["spatial_grid_cell_size_m"]
        self.grid_points, self.grid_n = self.topology.build_sector_rhombus_grid(spatial_grid_cell_size_m)
        self.num_grid_cells = self.grid_n * self.grid_n

        # Derive the standard region count from the near/mid/far partition.
        self.num_own_regions = len(NEAR_MID_FAR_REGION_NAMES)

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

        # Retain antenna settings for radio map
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

        # KPI manager
        self.kpi_manager = KpiManager(sector_etilts, bs_tx_power_w, noise_power_w, bs_xy,
                                      self.topology.neighbor_ids, self.topology.max_neighbors,
                                      self.topology.sector_adjacency)

        # Calibrate region masks before placing UEs.
        self._build_hotspot_region_lut()

        # Calibrate the indoor/outdoor LUT before placing UEs -- mobility construction
        # samples reference points honoring both region and indoor/outdoor labels.
        indoor_outdoor_rng = np.random.default_rng(environment_seed + 1)
        blocks_cfg = topology_cfg["sector_blocks"]
        self.topology.build_indoor_outdoor_lut(
            indoor_outdoor_rng, self.grid_points,
            ring_cuts=(float(self.topology.min_bs_ut_dist), self.hotspot_near_dist_m, self.hotspot_far_dist_m),
            angle_slices=tuple(blocks_cfg["angle_slices"]), outdoor_quota=tuple(blocks_cfg["outdoor_quota"]))

        # Initial locations and single mobility instance (one measurement/interval).
        environment_generator = torch.Generator(device=self.topology.bs_loc.device)
        environment_generator.manual_seed(environment_seed)

        hotspot_deviation_radius = hotspot_cfg["deviation_radius_m"]
        hotspot_transition_matrix = hotspot_cfg.get("transition_matrix")
        mobility_kwargs = dict(
            topo=self.topology, generator=environment_generator,
            num_clusters_per_sector=num_clusters_per_sector,
            num_ues_per_cluster=num_ues_per_cluster, ut_height=ut_height,
            deviation_radius=hotspot_deviation_radius,
            deviation_radius_tangential=hotspot_cfg.get("deviation_radius_tangential_m"),
            near_far_cutoffs=(self.hotspot_near_dist_m, self.hotspot_far_dist_m),
            member_walk_step=member_walk_step_m,
            hotspot_hold_steps=hotspot_cfg["hotspot_hold_steps"], demand_states=hotspot_cfg["demand_states"],
            outdoor_ratio=outdoor_ratio,
            state_transition_mode=mobility_submode,
            transition_matrix=hotspot_transition_matrix,
            mid_always_outdoor=bool(topology_cfg.get("mid_always_outdoor", True)),
        )
        self.mobility = HotspotDemandMobility(**mobility_kwargs)

        # UT orientation and mobility
        self.ut_orientations = torch.zeros(1, num_ut, 3,
                                           dtype=self.topology.bs_loc.dtype, device=self.topology.bs_loc.device)
        self.ut_velocities = torch.zeros_like(self.ut_orientations)
        # Indoor/outdoor status comes from the mobility model's own location-based
        # cluster_is_indoor (re-evaluated at every hotspot transition -- see
        # _redraw_in_state, called below and after every transition in step_environment).
        self._redraw_in_state()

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

        # Controllers: every approach starts at downtilt.initial_tilt_deg.
        if self.adaptive_legacy_controller_type == "clb":
            self.adaptive_legacy_controller = ClbTiltController(
                num_sectors=self.num_bs,
                initial_tilt_deg=self.initial_tilt_deg,
                theta_min_deg=self.downtilt_sweep_deg.min(),
                theta_max_deg=self.downtilt_sweep_deg.max(),
                tilt_step_deg=self.adaptive_legacy_tilt_step_deg,
                os_threshold=self.adaptive_legacy_os_threshold,
                bc_threshold=self.adaptive_legacy_bc_threshold,
                seed=self.algorithm_seed,
                neighborhood=self.topology.sector_adjacency_all_sides | np.eye(self.num_bs, dtype=bool),
                **self.clb_cfg,
            )
        else:
            self.adaptive_legacy_controller = AdaptiveLegacyTiltController(
                num_sectors=self.num_bs,
                initial_tilt_deg=self.initial_tilt_deg,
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
        assert self.state_type in ("region_aligned", "cell_aligned", "measurement_only"), \
            "algorithms.drl.state_type must be 'region_aligned', 'cell_aligned', or 'measurement_only'"
        self.tile_info = None
        num_valid_tiles = None
        if self.state_type == "cell_aligned":
            tile_map, tile_names = build_tile_map(self.topology, self.grid_points, self.num_bs)
            self.tile_info = RegionInfoProvider(self.num_bs, tile_map, tile_names)
            num_valid_tiles = self.tile_info.num_regions

        # Sector-wide provider for measurement_only
        self.sector_wide_info = None
        if self.state_type == "measurement_only":
            single_map, single_names = build_single_region_map(self.num_grid_cells)
            self.sector_wide_info = RegionInfoProvider(self.num_bs, single_map, single_names)

        self.include_all_ue_sinr = bool(drl_cfg.get("include_all_ue_sinr", False))
        # all: SINR over all UEs in the sector; non_anchor: only UEs without known location.
        self.all_ue_sinr_scope = drl_cfg.get("all_ue_sinr_scope", "all")
        assert self.all_ue_sinr_scope in ("all", "non_anchor"), "all_ue_sinr_scope must be 'all' or 'non_anchor'"
        self._last_all_ue_sinr = None
        num_features = num_features_for(
            self.state_type, num_own_regions=self.num_own_regions, num_sectors=self.num_bs,
            num_valid_cells=num_valid_tiles,
            include_tilt=self.state_include_tilt, include_all_ue_sinr=self.include_all_ue_sinr,
        )
        self.drl_policy = create_policy(
            self.policy_name, self.num_bs, num_features=num_features,
            num_actions=len(self.drl_action_grid_deg), action_grid_deg=self.drl_action_grid_deg,
            dqn_kwargs=self.dqn_kwargs,
            ppo_kwargs={**self.ppo_kwargs, "neighbor_ids": self.topology.neighbor_ids},
            # Default small per-sector networks to CPU; DRL_DEVICE overrides the device.
            algorithm_seed=self.algorithm_seed, device=os.environ.get("DRL_DEVICE", "cpu"),
            expose_diagnostics=self.diagnostics_enabled and self.diagnostics_log_q_values,
        )
        self.drl_controller = RLTiltController(self.drl_policy, self.num_bs, initial_tilt_idx=self.initial_tilt_idx)
        assert self.async_schedule in ("sync", "async"), "async_schedule must be 'sync' or 'async'"

        # Construct diagnostics only when enabled.
        self.diagnostics_logger = None
        if self.diagnostics_enabled:
            if self.state_type == "cell_aligned":
                feature_names = cell_state_feature_names(num_valid_tiles)
            elif self.state_type == "measurement_only":
                feature_names = measurement_only_state_feature_names(include_tilt=self.state_include_tilt)
            else:
                feature_names = state_feature_names(self.num_own_regions, NEAR_MID_FAR_REGION_NAMES,
                                                    include_tilt=self.state_include_tilt,
                                                    include_all_ue_sinr=self.include_all_ue_sinr)
            self.diagnostics_logger = DrlDiagnosticsLogger(
                self.num_bs, self.drl_action_grid_deg, self.policy_name, feature_names)

        self._interval_step_losses = []
        self._interval_last_reward = np.full(self.num_bs, np.nan)

        # Near/mid/far provider: region_aligned own-state, cell_aligned's far-neighbor
        # column, and radio_map non-anchor inference. Reward is tracked separately.
        near_mid_far_map, near_mid_far_names = build_near_mid_far_map(
            self._hotspot_near_mask, self._hotspot_mid_mask)
        self.region_info = RegionInfoProvider(self.num_bs, near_mid_far_map, near_mid_far_names)
        single_map, single_names = build_single_region_map(self.num_grid_cells)
        self.all_ue_info = RegionInfoProvider(self.num_bs, single_map, single_names)
        self.reward_tracker = CoverageRewardTracker(self.num_bs, self.num_ut)

        # Anchors: "outdoor" makes outdoor clusters anchors (location known), indoor clusters not.
        # "mid_prioritized_balanced" (pre-2026-11-29 behavior) gives each sector as many anchors as it has
        # outdoor clusters, takes the mid cluster first, spreads the rest evenly over near/far, and ignores
        # indoor/outdoor when choosing. Hotspot transitions refresh the mask.
        self.anchor_selection = topology_cfg.get("anchor_selection", "outdoor")
        assert self.anchor_selection in ("outdoor", "mid_prioritized_balanced"), \
            "topology.anchor_selection must be 'outdoor' or 'mid_prioritized_balanced'"
        self._anchor_rng = np.random.default_rng(environment_seed + 2)
        self._redraw_location_reporting_mask()
        # Choose whether unknown regions are excluded or inferred from the radio map.
        self.non_anchor_region_handling = drl_cfg.get("non_anchor_region_handling", "exclude")
        assert self.non_anchor_region_handling in ("exclude", "radio_map"), \
            "non_anchor_region_handling must be 'exclude' or 'radio_map'"
        self.non_anchor_region_handling = drl_cfg.get("non_anchor_region_handling", "exclude")
        assert self.non_anchor_region_handling in ("exclude", "radio_map"), \
            "non_anchor_region_handling must be 'exclude' or 'radio_map'"
        self.radio_map_kde_bandwidth_rsrp_db = float(drl_cfg.get("radio_map_kde_bandwidth_rsrp_db", 2.0))
        self.radio_map_kde_bandwidth_sinr_db = float(drl_cfg.get("radio_map_kde_bandwidth_sinr_db", 2.0))
        self.radio_map_neighbours = int(drl_cfg.get("radio_map_neighbours", 0))
        # Which grid spots each sector's radio map uses: its own rhombus, or the area it serves.
        # True restores all random generators after radio-map builds, so radio-map runs see the same UE
        # channel draws as non-radio-map runs; False lets the builds advance them (pre-2026-11-29 behavior).
        self.radio_map_preserve_rng = bool(drl_cfg.get("radio_map_preserve_rng", True))
        self.radio_map_sector_area = drl_cfg.get("radio_map_sector_area", "rhombus")
        assert self.radio_map_sector_area in ("rhombus", "serving"), \
            "radio_map_sector_area must be 'rhombus' or 'serving'"
        self.radio_map_serving_margin_db = float(drl_cfg.get("radio_map_serving_margin_db", 0.0))
        self.non_anchor_inference = drl_cfg.get("non_anchor_inference", "bayesian")
        assert self.non_anchor_inference in ("bayesian", "mahalanobis", "gmm", "classifier"), \
            "non_anchor_inference must be 'bayesian', 'mahalanobis' or 'gmm'"
        self.bayesian_hard = bool(drl_cfg.get("bayesian_hard_assignment", False))
        self.gmm_components = int(drl_cfg.get("gmm_components", 3))
        prior = drl_cfg.get("prior")
        self.region_prior = None if prior is None else np.asarray(prior, dtype=float)
        self._environment_seed = environment_seed
        self._env_build_count = 0
        self.channel_all_los = False
        self.channel_all_los_indoor = False
        grid_inference = (self.non_anchor_region_handling == "radio_map"
                          and self.non_anchor_inference in ("bayesian", "mahalanobis", "gmm"))
        if grid_inference:
            assert drl_cfg.get("region_sector_mode", "serving") == "serving", \
                "bayesian/mahalanobis/gmm inference needs region_sector_mode='serving'"
        # The radio map is built from an environment table; UEs keep per-call draws.
        if grid_inference:
            with self._radio_map_rng_guard():
                self.env_table = self._build_env_table()
        else:
            self.env_table = None
        # Radio-map cells are rebuilt every interval from the UE shadowing draw (see step_environment).
        self.radio_map = None
        # radio_map_build: "conditioned" rebuilds the map every interval; "once" draws it once per run.
        self.radio_map_build = drl_cfg.get("radio_map_build", "conditioned")
        assert self.radio_map_build in ("conditioned", "once"), "radio_map_build must be 'conditioned' or 'once'"
        if grid_inference and self.radio_map_build == "once":
            self._conditioned_map = False
            with self._radio_map_rng_guard():
                self.radio_map = self._build_radio_map()
        else:
            self._conditioned_map = grid_inference
        self._map_step = 0
        # Region accounting sector
        self.region_sector_mode = drl_cfg.get("region_sector_mode", "serving")
        assert self.region_sector_mode in ("serving", "geographic"), \
            "region_sector_mode must be 'serving' or 'geographic'"
        # Radio-map inference must not read a non-anchor's position. Geographic accounting
        # assigns sectors from position, so only measurement-based serving accounting is allowed.
        # The radio-map classifier only resolves near/far (never an azimuthal position), but

        # DRL rewards use immediate pre/post-decision measurements on the same
        # channel snapshot. Adaptive Legacy scores before updating its tilt.
        logger.info("SimulationEngine constructed: num_bs=%d num_ut=%d num_tilt_control_intervals=%d "
                   "policy_name=%s state_type=%s async_schedule=%s", self.num_bs, self.num_ut,
                   self.num_tilt_control_intervals, self.policy_name, self.state_type, self.async_schedule)


    def _radio_map_rng_guard(self):
        """_preserve_rng_state() if radio_map_preserve_rng, else a no-op context."""
        return self._preserve_rng_state() if self.radio_map_preserve_rng else contextlib.nullcontext()

    @staticmethod
    @contextlib.contextmanager
    def _preserve_rng_state():
        """Restore every random generator after the block, so radio-map builds leave the UE channel draws unchanged.

        Covers Sionna's own generators (per-device torch, numpy, python; numpy/python are created lazily),
        the global torch CPU/CUDA, numpy and python generators.
        """
        import random as _pyrandom
        cfg = sionna_config
        torch_states = {dev: g.get_state() for dev, g in cfg._torch_rngs.items()}
        sn_np = None if cfg._np_rng is None else cfg._np_rng.bit_generator.state
        sn_py = None if cfg._py_rng is None else cfg._py_rng.getstate()
        np_state, py_state = np.random.get_state(), _pyrandom.getstate()
        cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        try:
            with torch.random.fork_rng(devices=cuda_devices):
                yield
        finally:
            for dev, state in torch_states.items():
                cfg._torch_rngs[dev].set_state(state)
            if sn_np is None:
                cfg._np_rng = None
            else:
                cfg._np_rng.bit_generator.state = sn_np
            if sn_py is None:
                cfg._py_rng = None
            else:
                cfg._py_rng.setstate(sn_py)
            np.random.set_state(np_state)
            _pyrandom.setstate(py_state)

    def _build_env_table(self):
        """Build an environment table for the radio map only, with a new seed on each rebuild.

        A separate channel model is used, and the global random states are restored, so the
        build does not shift placement.
        """
        import random as _pyrandom
        table_channel = self._channel_model_cls(**self._channel_model_kwargs)
        seed = self._environment_seed + 3 + self._env_build_count
        self._env_build_count += 1
        np_state, py_state = np.random.get_state(), _pyrandom.getstate()
        with torch.random.fork_rng(devices=[]):
            table = build_environment_table(table_channel, self.topology, self.ut_height,
                                            np.random.default_rng(seed),
                                            all_los=self.channel_all_los,
                                            all_los_indoor=self.channel_all_los_indoor)
        np.random.set_state(np_state)
        _pyrandom.setstate(py_state)
        return table

    def _build_radio_map(self) -> VirtualGridRadioMap:
        """Build the grid's ground-truth state from the environment table (see helpers/radio_map.py)."""
        channel_model = self._channel_model_cls(**self._channel_model_kwargs)
        return build_radio_map(channel_model, self.topology, self.grid_points, self.ut_height,
                               self.env_table, self.kpi_manager, force_los=self.force_los,
                               disable_shadow_fading=self.disable_shadow_fading)

    def _build_conditioned_radio_map(self, ue_xy: np.ndarray) -> VirtualGridRadioMap:
        """Radio map for this interval, with cell shadowing from this interval's UE values.

        Each cell takes the weighted average of the UE values (weights exp(-d/D)) plus a random
        deviation (see helpers/shadow_conditioning.py). A UE inside a cell sets that cell's value.
        """
        from .channel.environment_table import AREA_HALF_M, CELL_M, NUM_CELLS_1D
        from .channel.shadow_conditioning import cell_shadowing, kernel_weights, sigma_db
        self._map_step += 1
        rng = np.random.default_rng([self._environment_seed + 11, self._map_step])
        sf_lin = self.channel_model._lsp.sf.detach().cpu().numpy()[0]         # [num_bs, num_ut]
        los = self.channel_model._scenario._los.detach().cpu().numpy()[0]      # [num_bs, num_ut]
        ue_sf_db = 10.0 * np.log10(sf_lin)
        num_bs = self.num_bs
        n = self.grid_points.shape[1]
        cell_los = np.zeros((num_bs, num_bs, n), dtype=bool)
        cell_sf = np.zeros((num_bs, num_bs, n))
        half_cell = 5.0  # grid spacing is 10 m: a UE within 5 m of a cell centre is in that cell
        for s in range(num_bs):
            cxy = self.grid_points[s]
            indoor = self.topology.block_label(cxy)
            w = kernel_weights(cxy, ue_xy)                                     # [cells, UEs], same for all BS
            dists = np.linalg.norm(ue_xy[:, None, :] - cxy[None, :, :], axis=-1)
            nearest = np.argmin(dists, axis=1)
            in_cell = dists[np.arange(ue_xy.shape[0]), nearest] <= half_cell
            ix = np.clip(np.floor((cxy[:, 0] + AREA_HALF_M) / CELL_M).astype(int), 0, NUM_CELLS_1D - 1)
            iy = np.clip(np.floor((cxy[:, 1] + AREA_HALF_M) / CELL_M).astype(int), 0, NUM_CELLS_1D - 1)
            cidx = iy * NUM_CELLS_1D + ix
            for b in range(num_bs):
                draw_los = (rng.random(n) < self.env_table["p_los"][b][cidx]) & ~indoor
                sf_c = cell_shadowing(w, ue_sf_db[b], sigma_db(draw_los), rng)
                for c in np.unique(nearest[in_cell]):
                    members = np.where(in_cell & (nearest == c))[0]
                    sf_c[c] = ue_sf_db[b][members].mean()
                    draw_los[c] = los[b][members[0]]
                cell_los[s, b] = draw_los
                cell_sf[s, b] = sf_c
        channel_model = self._channel_model_cls(**self._channel_model_kwargs)
        return build_radio_map(channel_model, self.topology, self.grid_points, self.ut_height,
                               self.env_table, self.kpi_manager, cell_los=cell_los, cell_sf_db=cell_sf,
                               force_los=self.force_los, disable_shadow_fading=self.disable_shadow_fading)

    def _build_hotspot_region_lut(self) -> None:
        """Label each grid cell of a sector as excluded, near, mid or far, and install the lookup table.

        The label comes from the cell centre's distance to the site (hotspot_near_dist_m,
        hotspot_far_dist_m, min_bs_ut_dist_m). Cluster placement and the regional statistics read
        a point's region from the cell it falls in. Called once, before mobility construction.
        """
        near_mask, mid_mask, far_mask = self._hotspot_region_lut_radial()
        self.topology.set_hotspot_region_lut(near_mask, mid_mask, far_mask)
        self._hotspot_near_mask = near_mask
        self._hotspot_mid_mask = mid_mask
        self._hotspot_far_mask = far_mask

    def _hotspot_region_lut_radial(self) -> tuple:
        """Classify grid cells using radial distances and the configured cutoffs.

        Sector grids are rotationally equivalent, so the lookup uses sector 0.
        No channel measurement is needed.

        :output: (near_mask, mid_mask, far_mask), each [grid_n, grid_n] bool.
        """
        topo = self.topology
        n = self.grid_n
        bs_xy0, _, _ = topo.sector_basis(0)
        dist0 = np.linalg.norm(self.grid_points[0] - bs_xy0[None, :], axis=-1).reshape(n, n)
        excluded = dist0 < float(topo.min_bs_ut_dist)

        near_mask = (~excluded) & (dist0 < self.hotspot_near_dist_m)
        mid_mask = (~excluded) & (dist0 >= self.hotspot_near_dist_m) & (dist0 < self.hotspot_far_dist_m)
        # Explicit, not a ~near & ~mid catch-all: that catch-all would otherwise also
        # swallow the excluded (too-close-to-site) cells into "far".
        far_mask = (~excluded) & (dist0 >= self.hotspot_far_dist_m)
        logger.info("hotspot region LUT calibrated: n=%d near=%d mid=%d far=%d excluded=%d (radial, "
                   "%.0f/%.0f m cuts)", n, int(near_mask.sum()), int(mid_mask.sum()), int(far_mask.sum()),
                   int(excluded.sum()), self.hotspot_near_dist_m, self.hotspot_far_dist_m)
        return near_mask, mid_mask, far_mask

    def _region_idx_from_dist(self, dist: np.ndarray) -> np.ndarray:
        """Classify distances-to-site into near/mid/far indices (0/1/2); excluded zone is far."""
        excluded = dist < float(self.topology.min_bs_ut_dist)
        near = (~excluded) & (dist < self.hotspot_near_dist_m)
        mid = (~excluded) & (dist >= self.hotspot_near_dist_m) & (dist < self.hotspot_far_dist_m)
        return np.where(near, 0, np.where(mid, 1, 2))

    def _resolve_serving_idx(self, power_w: np.ndarray) -> np.ndarray:
        """Resolve each UE's serving sector without updating handover history.

        :param power_w: [num_sectors, num_ue] received power [W].
        :output: [num_ue] serving sector index.
        """
        power_db = 10.0 * np.log10(power_w)[None, :, :]
        if self.ho_mode == "a3_hysteresis":
            return self.kpi_manager.resolve_serving_idx_with_hysteresis(
                power_db, self._serving_idx["drl"], self.a3_hysteresis_db, sector_axis=1)[0]
        return power_db.argmax(axis=1)[0]

    def _serving_sector_and_region(self, ut_xy: np.ndarray, power_w: np.ndarray) -> tuple:
        """Resolve each UE's serving sector and its region relative to that sector's site.

        :param ut_xy: [num_ue, 2] true UE positions [m].
        :param power_w: [num_sectors, num_ue] received power [W].
        :output: (serving_idx, region_idx), each [num_ue] int.
        """
        serving_idx = self._resolve_serving_idx(power_w)
        bs_xy = self.topology.bs_loc[0, :, :2].detach().cpu().numpy()
        dist_to_serving = np.linalg.norm(ut_xy - bs_xy[serving_idx], axis=1)
        region_idx = self._region_idx_from_dist(dist_to_serving)
        return serving_idx, region_idx

    def _serving_area_ground_truth(self, live_tilt_deg) -> tuple:
        """Per-sector radio-map spots defined by serving area instead of the sector's own rhombus.

        Every grid spot of the network is a candidate for every sector s. Spot values are what a UE
        served by s would measure there: RSRP from s and SINR with s as server. A spot belongs to s
        when s is the strongest sector there (or within radio_map_serving_margin_db of it); its region
        is near/mid/far by distance from s's site, as for UEs. Other spots get region -1 for s.

        :param live_tilt_deg: [num_bs] current tilts [deg].
        :output: (gt_rsrp_db, gt_sinr_db, gt_region_idx), each [num_bs, num_spots].
        """
        self.radio_map.evaluate(live_tilt_deg)
        rsrp_dbm = self.radio_map._bs_rsrp_db.reshape(self.num_bs, -1)              # [tx sector, spot]
        power_w = 10.0 ** ((rsrp_dbm - 30.0) / 10.0)
        total_w = power_w.sum(axis=0, keepdims=True)
        sinr_db = 10.0 * np.log10(power_w / (total_w - power_w + self.kpi_manager.noise_power_w))
        best_dbm = rsrp_dbm.max(axis=0, keepdims=True)
        owned = rsrp_dbm >= best_dbm - self.radio_map_serving_margin_db             # [sector, spot]
        spot_xy = np.asarray(self.grid_points).reshape(-1, np.asarray(self.grid_points).shape[-1])[:, :2]
        bs_xy = self.topology.bs_loc[0, :, :2].detach().cpu().numpy()
        dist = np.linalg.norm(spot_xy[None, :, :] - bs_xy[:, None, :], axis=-1)    # [sector, spot]
        region = self._region_idx_from_dist(dist)
        region = np.where(owned & (dist >= float(self.topology.min_bs_ut_dist)), region, -1)
        return rsrp_dbm, sinr_db, region

    def _redraw_in_state(self) -> None:
        """Refresh per-UE indoor/outdoor status from the mobility model's current,
        location-based cluster_is_indoor labels.

        Called at initialization and after hotspot transitions.
        """
        member_group_idx_np = self.mobility.member_group_idx.detach().cpu().numpy()
        is_indoor = self.mobility.cluster_is_indoor[member_group_idx_np]
        self.in_state = torch.as_tensor(is_indoor, dtype=torch.bool,
                                        device=self.topology.bs_loc.device).unsqueeze(0)

    def _redraw_location_reporting_mask(self) -> None:
        """Refresh per-UE anchor status: a UE is an anchor exactly when its cluster is outdoor.

        Called at initialization and after hotspot transitions.
        """
        member_group_idx_np = self.mobility.member_group_idx.detach().cpu().numpy()
        cluster_is_anchor = ~np.asarray(self.mobility.cluster_is_indoor, dtype=bool)
        if self.anchor_selection == "mid_prioritized_balanced":
            cluster_is_anchor = self._mid_prioritized_balanced_anchors(cluster_is_anchor)
        self.location_reporting_mask = cluster_is_anchor[member_group_idx_np]
        logger.debug("_redraw_location_reporting_mask: anchor_clusters=%d/%d anchor_ue_frac=%.3f",
                    int(cluster_is_anchor.sum()), cluster_is_anchor.size,
                    float(self.location_reporting_mask.mean()))

    def _mid_prioritized_balanced_anchors(self, cluster_is_outdoor: np.ndarray) -> np.ndarray:
        """Pre-2026-11-29 anchor rule. Per sector: anchor count = round(outdoor share * clusters), at least 1;
        the mid cluster(s) first, the rest balanced over near/far (random tie-break); indoor/outdoor ignored.

        :param cluster_is_outdoor: [num_clusters] bool.
        :output: [num_clusters] bool anchor flags.
        """
        cluster_gnss_prob = cluster_is_outdoor.astype(float)
        cluster_sector = self.mobility.cluster_sector
        cluster_type = self.mobility.cluster_type
        cluster_is_anchor = np.zeros(cluster_is_outdoor.size, dtype=bool)
        for s in range(self.num_bs):
            region_idx = {rt: np.where((cluster_sector == s) & (cluster_type == rt))[0]
                          for rt in ("near", "mid", "far")}
            total_clusters_s = sum(idx.size for idx in region_idx.values())
            if total_clusters_s == 0:
                continue
            p = float(np.mean(cluster_gnss_prob[np.concatenate(list(region_idx.values()))]))
            target_total = 0 if p <= 0.0 else min(total_clusters_s, max(1, int(round(p * total_clusters_s))))
            k = {rt: 0 for rt in region_idx}
            k["mid"] = min(region_idx["mid"].size, target_total)
            remaining = target_total - k["mid"]
            regions_to_fill = {"near": region_idx["near"], "far": region_idx["far"]}
            while remaining > 0:
                candidates = [rt for rt, idx in regions_to_fill.items() if k[rt] < idx.size]
                if not candidates:
                    break
                min_k = min(k[rt] for rt in candidates)
                tied = [rt for rt in candidates if k[rt] == min_k]
                rt = tied[int(self._anchor_rng.integers(len(tied)))] if len(tied) > 1 else tied[0]
                k[rt] += 1
                remaining -= 1
            for region_type, idx in region_idx.items():
                if k[region_type] > 0:
                    chosen = self._anchor_rng.choice(idx, size=k[region_type], replace=False)
                    cluster_is_anchor[chosen] = True
        return cluster_is_anchor

    def _measure_and_pool(self, state, sector_idx, cell_idx, ut_xy, live_tilt_deg, closes) -> tuple:
        """Resolve power and collect state features, coverage, and reward at live_tilt_deg.

        Returns near/mid/far own-region features (occupancy, SINR p25/50/75), the
        far-region neighbor aggregate (occupancy, SINR p50; this is what every
        state type's neighbor features read, including cell_aligned's --
        there's no need for a separate per-state neighbor computation, since they're
        all the same near/mid/far classification), reward, state_ready, the raw
        total covered count, and two tile-state outputs.
        Inactive optional providers return None entries. Capture the raw count
        before counters reset so delta rewards can compare pre/post-decision
        measurements.

        Each call completes an accumulate/compute cycle; drl_process_turn calls it
        before and after applying an action.
        """
        power_w = self.kpi_manager.resolve_power_at_tilt(state, live_tilt_deg)[0]

        # Per-UE SINR/RSRP with the same attachment rule as scoring (A3 hysteresis on the DRL's
        # attachment history, read but not updated here), so state and reward match reported coverage.
        ho_kwargs = ({"previous_serving_idx": self._serving_idx["drl"], "hysteresis_db": self.a3_hysteresis_db}
                     if self.ho_mode == "a3_hysteresis" and self.measurement_attachment == "scoring" else {})
        kpis = self.kpi_manager.compute_ue_kpis(power_w[None, :, :], **ho_kwargs)
        sinr_db = kpis["sinr_db"][0]
        rsrp_db = kpis["rsrp_dbm"][0]
        covered_ue = sinr_db > self.coverage_threshold_db
        if self.rsrp_threshold_dbm is not None:
            covered_ue = covered_ue & (kpis["rsrp_dbm"][0] > self.rsrp_threshold_dbm)

        if self.state_type == "measurement_only":
            # Pool all UEs per serving sector
            sector_wide_idx = self._resolve_serving_idx(power_w)
            self.sector_wide_info.accumulate(sector_wide_idx, cell_idx, sinr_db)
            _, own_sinr_p25, own_sinr_p50, own_sinr_p75 = self.sector_wide_info.compute()
            own_occupancy = None
            own_sinr_p25, own_sinr_p50, own_sinr_p75 = own_sinr_p25[:, 0], own_sinr_p50[:, 0], own_sinr_p75[:, 0]
            all_occupancy, all_sinr_p50 = None, own_sinr_p50
        else:
            # Region accounting sector
            if self.region_sector_mode == "serving":
                region_sector_idx, region_idx_true = self._serving_sector_and_region(ut_xy, power_w)
            else:
                region_sector_idx = sector_idx
                cell_to_region0 = self.region_info.cell_to_region[0]
                region_idx_true = cell_to_region0[np.clip(cell_idx, 0, len(cell_to_region0) - 1)]

            # Apply the configured region inclusion/inference rule to state features.
            own_region_mask, near_mid_far_override = None, None
            if self.non_anchor_region_handling == "exclude":
                own_region_mask = self.location_reporting_mask
                near_mid_far_override = region_idx_true
                self.region_info.accumulate(region_sector_idx, cell_idx, sinr_db,
                                            inclusion_mask=own_region_mask,
                                            region_idx_override=near_mid_far_override)
            elif self.non_anchor_inference == "classifier" and self.non_anchor_region_handling == "radio_map":
                region_idx_override = classify_non_anchor_regions(
                    region_sector_idx, cell_idx, rsrp_db, sinr_db, self.location_reporting_mask,
                    self.region_info.cell_to_region[0], self.region_info.region_names, self.num_bs)
                self.region_info.accumulate(region_sector_idx, cell_idx, sinr_db,
                                            region_idx_override=region_idx_override)
            else:
                # Grid radio map: anchors keep their known region; non-anchors are inferred from the map.
                if self.radio_map_sector_area == "serving":
                    gt_rsrp_db, gt_sinr_db, gt_region_idx = self._serving_area_ground_truth(live_tilt_deg)
                else:
                    gt_rsrp_db, gt_sinr_db = self.radio_map.evaluate(live_tilt_deg)
                    gt_region_idx = self.region_info.cell_to_region
                anchor_region_idx = np.where(self.location_reporting_mask, region_idx_true, -1)
                assert self.radio_map_sector_area == "rhombus" or self.non_anchor_inference == "bayesian", \
                    "radio_map_sector_area='serving' is implemented for bayesian inference only"
                if self.non_anchor_inference == "gmm":
                    region_weights = gmm_region_weights(
                        region_sector_idx, rsrp_db, sinr_db, self.location_reporting_mask, anchor_region_idx,
                        gt_rsrp_db, gt_sinr_db, self.region_info.cell_to_region, self.region_info.num_regions,
                        self.gmm_components, prior=self.region_prior)
                elif self.non_anchor_inference == "bayesian":
                    neighbour_kwargs = {}
                    if self.radio_map_neighbours > 0:
                        assert self.radio_map_sector_area == "rhombus", \
                            "radio_map_neighbours > 0 is implemented for radio_map_sector_area='rhombus' only"
                        with np.errstate(divide="ignore"):
                            bs_rsrp_meas = (10.0 * np.log10(power_w) + 30.0).T  # [num_ue, num_bs]
                        neighbour_kwargs = dict(
                            neighbor_ids=np.asarray(self.topology.neighbor_ids), bs_rsrp_meas=bs_rsrp_meas,
                            gt_bs_rsrp=self.radio_map.bs_rsrp(live_tilt_deg),
                            num_neighbours=self.radio_map_neighbours,
                            bandwidth_neighbour_db=self.radio_map_kde_bandwidth_rsrp_db)
                    region_weights = bayesian_region_weights(
                        region_sector_idx, rsrp_db, sinr_db, self.location_reporting_mask, anchor_region_idx,
                        gt_rsrp_db, gt_sinr_db, gt_region_idx, self.region_info.num_regions,
                        self.radio_map_kde_bandwidth_rsrp_db, self.radio_map_kde_bandwidth_sinr_db,
                        prior=self.region_prior, **neighbour_kwargs)
                    if self.bayesian_hard:
                        # Hard variant: each non-anchor goes fully to its most probable region.
                        non_anchor = ~self.location_reporting_mask & (region_sector_idx >= 0)
                        hard = np.zeros_like(region_weights)
                        hard[np.arange(self.num_ut), region_weights.argmax(axis=1)] = 1.0
                        region_weights[non_anchor] = hard[non_anchor]
                else:
                    region_weights = mahalanobis_region_weights(
                        region_sector_idx, rsrp_db, sinr_db, self.location_reporting_mask, anchor_region_idx,
                        gt_rsrp_db, gt_sinr_db, self.region_info.cell_to_region, self.region_info.num_regions)
                for r in range(self.region_info.num_regions):
                    self.region_info.accumulate(region_sector_idx, cell_idx, sinr_db,
                                                region_idx_override=np.full(self.num_ut, r),
                                                weights=region_weights[:, r])
            own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75 = self.region_info.compute()
            far_idx = self.region_info.region_names.index("far")
            all_occupancy, all_sinr_p50 = own_occupancy[:, far_idx], own_sinr_p50[:, far_idx]
            if self.include_all_ue_sinr:
                # Sector-wide SINR over ALL UEs (serving-sector accounting), anchors and non-anchors alike.
                all_serving = self._resolve_serving_idx(power_w)
                scope_mask = None if self.all_ue_sinr_scope == "all" else ~self.location_reporting_mask
                self.all_ue_info.accumulate(all_serving, cell_idx, sinr_db, inclusion_mask=scope_mask)
                a_count, a25, a50, a75 = self.all_ue_info.compute()
                # Last entry: UE count behind the percentiles, so empty sectors (not anchor-empty ones) read 0.
                self._last_all_ue_sinr = (a25[:, 0], a50[:, 0], a75[:, 0], a_count[:, 0])

        # Coverage reward
        self.reward_tracker.accumulate(sector_idx, covered_ue)
        covered_count_total = float(self.reward_tracker.sector_covered_count.sum())
        reward = self.reward_tracker.compute(closes)
        state_ready = np.ones(self.num_bs, dtype=bool)

        tile_result = (None, None)
        if self.tile_info is not None:
            # Inferred regions can feed the far-neighbor aggregate (above), but not fine-tile
            # features. Keep own-tile features restricted to location-known UEs.
            tile_own_mask = self.location_reporting_mask \
                if self.non_anchor_region_handling == "radio_map" else own_region_mask
            self.tile_info.accumulate(sector_idx, cell_idx, sinr_db, inclusion_mask=tile_own_mask)
            tile_own_occupancy, _, tile_own_sinr_p50, _ = self.tile_info.compute()
            tile_result = (tile_own_occupancy, tile_own_sinr_p50)

        return (own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75, all_occupancy, all_sinr_p50,
               reward, state_ready, covered_count_total, *tile_result)

    def _build_state_observations(self, tilt_norm, own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75,
                                  all_occupancy, all_sinr_p50, tile_own_occupancy, tile_own_sinr_p50) -> np.ndarray:
        """Build the selected observation layout from one measurement's provider outputs.

        all_occupancy/all_sinr_p50 (the near/mid/far far column) serve as the neighbor
        aggregate for every state type, including cell_aligned.
        """
        if self.state_type == "cell_aligned":
            return compute_cell_state(
                own_tilt_norm=tilt_norm, own_occupancy=tile_own_occupancy, own_sinr_p50=tile_own_sinr_p50,
                all_occupancy=all_occupancy, all_sinr_p50=all_sinr_p50,
                neighbor_ids=self.topology.neighbor_ids,
            )
        if self.state_type == "measurement_only":
            return compute_measurement_only_state(
                own_tilt_norm=tilt_norm, own_sinr_p25=own_sinr_p25, own_sinr_p50=own_sinr_p50,
                own_sinr_p75=own_sinr_p75, neighbor_sinr_p50=all_sinr_p50,
                neighbor_ids=self.topology.neighbor_ids, include_tilt=self.state_include_tilt,
            )
        return compute_region_state(
            own_tilt_norm=tilt_norm, own_occupancy=own_occupancy,
            own_sinr_p25=own_sinr_p25, own_sinr_p50=own_sinr_p50, own_sinr_p75=own_sinr_p75,
            all_occupancy=all_occupancy, all_sinr_p50=all_sinr_p50,
            all_ue_sinr=self._last_all_ue_sinr if self.include_all_ue_sinr else None,
            neighbor_ids=self.topology.neighbor_ids, include_tilt=self.state_include_tilt,
        )

    def drl_process_turn(self, state, sector_idx, cell_idx, ut_xy, closes, live_tilt_deg, training: bool = True):
        """Decide, apply, and learn from one immediate pre/post-measurement transition.

        :param state: fixed LargeScaleState shared by every turn in this interval.
        :param sector_idx, cell_idx: [num_ue] fixed geographic grid assignments.
        :param ut_xy: [num_ue, 2] true UE positions [m], fixed for this interval.
        :param closes: [num_bs] bool; all sectors for sync or one sector for async.
        :param live_tilt_deg: [num_bs] tilt angles, updated in place for closing sectors.
        :param training: forwarded to the controller's decide() and learn().
        """
        logger.function("drl_process_turn start: closes=%d", int(closes.sum()))

        # Pre-decision measurement
        (own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75,
         all_occupancy, all_sinr_p50, _pre_reward, pre_state_ready, pre_covered_total,
         tile_own_occupancy, tile_own_sinr_p50) = (
            self._measure_and_pool(state, sector_idx, cell_idx, ut_xy, live_tilt_deg, closes))
        pre_tilt_norm = (live_tilt_deg - self.tilt_deg_min) / (self.tilt_deg_max - self.tilt_deg_min)
        pre_observations = self._build_state_observations(
            pre_tilt_norm, own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75, all_occupancy, all_sinr_p50,
            tile_own_occupancy, tile_own_sinr_p50)
        logger.debug("drl_process_turn: pre-decision observation shape=%s", pre_observations.shape)

        # Save the pre-decision tilt assignment for diagnostics.
        diag_pending = None
        if self.diagnostics_logger is not None:
            diag_pending = {}
            for s in np.where(closes)[0]:
                diag_pending[s] = dict(
                    tilt_before_deg=float(live_tilt_deg[s]),
                    action_before_idx=int(self.drl_controller.tilt_idx[s]),
                )

        # Action selection and immediate application
        self.drl_controller.decide(pre_observations, training=training, has_data=pre_state_ready, schedule=closes)
        for s in np.where(closes)[0]:
            live_tilt_deg[s] = self.drl_action_grid_deg[self.drl_controller.tilt_idx[s]]

        # Post-decision measurement
        (own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75,
         all_occupancy, all_sinr_p50, reward_per_sector, post_state_ready, post_covered_total,
         tile_own_occupancy, tile_own_sinr_p50) = (
            self._measure_and_pool(state, sector_idx, cell_idx, ut_xy, live_tilt_deg, closes))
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
            tile_own_occupancy, tile_own_sinr_p50)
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
            self._redraw_in_state()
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
        if self._conditioned_map:
            with self._radio_map_rng_guard():
                self.radio_map = self._build_conditioned_radio_map(ut_loc[0, :, :2].detach().cpu().numpy())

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
                rsrp_threshold_dbm=self.rsrp_threshold_dbm, return_counts=self.adaptive_legacy_controller_type == "clb",
                ut_loc=ut_loc[None, :, :], edge_percentile=self.adaptive_legacy_edge_percentile,
                distance_threshold_m=self.distance_threshold_m,
                overlap_margin_db=self.adaptive_legacy_overlap_margin_db,
                overshoot_adjacency=(self.topology.sector_adjacency_all_sides
                                     if self.adaptive_legacy_overshoot_neighbors == "all_sides" else None),
            )
            self.coverage_adaptive_legacy[interval] = adaptive_kpis["coverage"]
            self.sinr_percentiles_adaptive_legacy[:, interval] = np.percentile(adaptive_kpis["sinr_db"],
                                                                               self.sinr_percentiles)
            adaptive_has_data = ~(np.isnan(adaptive_kpis["overshoot"]) | np.isnan(adaptive_kpis["per_sector_coverage"]))
            extra = ({"total_coverage": float(adaptive_kpis["coverage"]),
                      "sector_covered": adaptive_kpis["per_sector_covered_count"]}
                     if self.adaptive_legacy_controller_type == "clb" else {})
            self.adaptive_legacy_controller.update(adaptive_kpis["overshoot"], adaptive_kpis["per_sector_coverage"],
                                                   has_data=adaptive_has_data, **extra)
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

            if self.diagnostics_logger is not None:
                self.diagnostics_logger.start_interval(interval)

            # Update the live tilt vector through this interval's DRL decisions,
            # then record and score the resulting assignment.
            live_tilt_deg = tilt_idx_to_deg(self.drl_controller.tilt_idx, self.drl_action_grid_deg)
            if self.run_algorithms != "adaptive_legacy":
                if self.async_schedule == "sync":
                    # One turn, whole network at once.
                    closes = np.ones(self.num_bs, dtype=bool)
                    self.drl_process_turn(state, sector_idx, cell_idx, ut_loc_this_interval[:, :2], closes,
                                          live_tilt_deg, training=True)
                else:
                    # Gauss-Seidel: sequential per-sector turns, tilt propagates within the interval.
                    for s in range(self.num_bs):
                        closes = np.zeros(self.num_bs, dtype=bool)
                        closes[s] = True
                        self.drl_process_turn(state, sector_idx, cell_idx, ut_loc_this_interval[:, :2], closes,
                                              live_tilt_deg, training=True)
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
                # Also write the per-decision state log, so a killed run keeps it up to the last flush.
                if self.diagnostics_logger is not None and (interval % 10 == 0 or is_last_interval):
                    self.diagnostics_logger.flush(os.path.join(os.path.dirname(checkpoint_path), self.diagnostics_out_subdir))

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
            )
        return results

    def _save_checkpoint(self, path) -> None:
        """Save recorded result arrays to path."""
        arrays = {k: v for k, v in self._collect_results().items() if isinstance(v, np.ndarray)}
        np.savez(path, **arrays)
        logger.debug("_save_checkpoint: wrote %d arrays to %s", len(arrays), path)
