"""Mobility models for the tilt-over-time study.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from .ue_drop import UeDropper
from helpers.utils import get_logger

logger = get_logger(__name__)

_HOTSPOT_REGION_TYPES = ("near", "mid", "far")


class MobilityModel:
    """Base mobility interface with current UE positions and interval stepping.

    :ivar ut_loc: [num_ut, 3] positions [m].
    """

    def __init__(self, ut_loc: torch.Tensor):
        self.ut_loc = ut_loc

    def step(self) -> torch.Tensor:
        """Advance to the next interval; updates and returns self.ut_loc."""
        raise NotImplementedError


class ReferencePointGroupMobility(MobilityModel):
    """Reference Point Group Mobility (Hong, Gerla, Pei & Chiang, 1999).

    Members retain offsets that take small, rejection-sampled random steps
    around a group reference point. When the reference point jumps, member
    positions are redrawn. One step corresponds to a tilt-control interval.

    Reference-point modes:
    - "random": hold for a uniform dwell in [1, waypoint_hold_steps], then
      jump to a new random destination.
    - "periodic": cycle through waypoints after each fixed dwell.
    - "markov": select the next waypoint from the transition matrix.

    Waypoint 0 is the starting reference point. Auto-generated waypoints stay
    within the home sector and cycle through near/mid/far regions.
    """

    def __init__(
        self,
        ut_loc: torch.Tensor,
        member_group_idx: torch.Tensor,
        start_xy_list,
        deviation_radius: float,
        member_walk_step: float,
        topo,
        generator=None,
        cluster_mobility_mode: str = "random",
        num_waypoints: int = None,
        waypoint_hold_steps: int = None,
        waypoint_transition_matrix=None,
        waypoints=None,
        cluster_home_sector=None,
        waypoint_min_dist_from_site: float = None,
    ):
        """Initialize groups, reference points, and waypoint behavior.

        :param ut_loc: [num_ut, 3] initial member positions [m].
        :param member_group_idx: [num_ut] member-to-group indices.
        :param start_xy_list: [num_groups, 2] initial reference points; waypoint 0.
        :param deviation_radius: maximum member offset [m].
        :param member_walk_step: per-step offset perturbation radius [m]; zero
            holds offsets fixed between group transitions.
        :param topo: CellularTopology for coverage and exclusion constraints.
        :param cluster_mobility_mode: "random", "periodic", or "markov".
        :param num_waypoints: waypoint count for periodic/Markov modes.
        :param waypoint_hold_steps: fixed dwell for periodic/Markov modes, or
            maximum random dwell for random mode.
        :param waypoint_transition_matrix: [num_waypoints, num_waypoints]
            row-stochastic matrix for Markov mode.
        :param waypoints: optional [num_groups, num_waypoints, 2] coordinates.
        :param cluster_home_sector: [num_groups] sector indices, required when
            generating periodic/Markov waypoints automatically.
        :param waypoint_min_dist_from_site: optional buffered site exclusion
            distance; defaults to topo.min_bs_ut_dist.
        """
        assert cluster_mobility_mode in ("random", "periodic", "markov"), \
            "cluster_mobility_mode must be 'random', 'periodic' or 'markov'"
        assert waypoint_hold_steps is not None and waypoint_hold_steps >= 1, \
            "waypoint_hold_steps (>=1) is required (bounds cluster_mobility_mode='random''s own random " \
            "per-group dwell, or is the fixed dwell for periodic/markov)"
        if cluster_mobility_mode in ("periodic", "markov"):
            assert num_waypoints is not None and num_waypoints >= 2, \
                "num_waypoints (>=2) is required for periodic/markov cluster_mobility_mode"
            if waypoints is None:
                assert cluster_home_sector is not None, \
                    "cluster_home_sector is required for auto-generated periodic/markov waypoints " \
                    "(unless explicit waypoints are given)"

        # Initialization
        self.dtype, self.device, self.generator = ut_loc.dtype, ut_loc.device, generator
        self.deviation_radius = deviation_radius
        self.member_walk_step = member_walk_step
        self.topo = topo
        self._sampler = UeDropper(topo, self.dtype, self.device, generator)
        self.member_group_idx = member_group_idx
        self._members_per_group = torch.bincount(member_group_idx).tolist()
        self.cluster_mobility_mode = cluster_mobility_mode
        self.waypoint_min_dist_from_site = (waypoint_min_dist_from_site if waypoint_min_dist_from_site is not None
                                            else topo.min_bs_ut_dist)
        self._step_count = 0

        # Reference points
        self.ref_xy = torch.tensor(start_xy_list, dtype=self.dtype, device=self.device)  # [num_groups, 2]
        num_groups = self.ref_xy.shape[0]
        self.hold_counter = torch.zeros(num_groups, dtype=torch.long, device=self.device)
        self.waypoint_hold_steps = waypoint_hold_steps

        if cluster_mobility_mode == "random":
            self.hold_duration = torch.randint(1, waypoint_hold_steps + 1, (num_groups,),
                                               generator=self.generator, device=self.device)
        else:
            self.num_waypoints = num_waypoints
            if cluster_mobility_mode == "markov":
                matrix = torch.as_tensor(waypoint_transition_matrix, dtype=self.dtype, device=self.device)
                assert matrix.shape == (num_waypoints, num_waypoints), \
                    f"waypoint_transition_matrix must be {num_waypoints}x{num_waypoints}, got {tuple(matrix.shape)}"
                row_sums = matrix.sum(dim=1)
                assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6), \
                    "waypoint_transition_matrix rows must each sum to 1"
                self.waypoint_transition_matrix = matrix
            if waypoints is not None:
                # Clone to avoid modifying the caller's waypoint tensor.
                self.waypoints = torch.as_tensor(waypoints, dtype=self.dtype, device=self.device).clone()
                assert self.waypoints.shape == (num_groups, num_waypoints, 2), \
                    f"waypoints must be [{num_groups}, {num_waypoints}, 2], got {tuple(self.waypoints.shape)}"
                # Use the starting reference point as waypoint 0.
                self.waypoints[:, 0, :] = self.ref_xy
            else:
                # Sample remaining waypoints in each home sector, cycling through hotspot
                # regions.
                home_sector_t = torch.as_tensor(cluster_home_sector, dtype=torch.long, device=self.device)
                if (home_sector_t < 0).any():
                    logger.warning("ReferencePointGroupMobility: %d group(s) fell outside every sector's "
                                  "rhombus -- falling back to sector 0 for those",
                                  int((home_sector_t < 0).sum()))
                    home_sector_t = torch.where(home_sector_t < 0, torch.zeros_like(home_sector_t), home_sector_t)
                self.waypoints = torch.zeros(num_groups, num_waypoints, 2, dtype=self.dtype, device=self.device)
                self.waypoints[:, 0, :] = self.ref_xy
                for w in range(1, num_waypoints):
                    region_type = _HOTSPOT_REGION_TYPES[w % len(_HOTSPOT_REGION_TYPES)]
                    for sector in torch.unique(home_sector_t).tolist():
                        idx = (home_sector_t == sector).nonzero(as_tuple=True)[0]
                        self.waypoints[idx, w, :] = self._sampler.hotspot_region_points(
                            sector, region_type, idx.numel(), self.deviation_radius,
                            min_dist_from_site=self.waypoint_min_dist_from_site)
            self.current_waypoint_idx = torch.zeros(num_groups, dtype=torch.long, device=self.device)

        # Retain member heights across position updates.
        self._z = ut_loc[:, 2:3].clone()

        super().__init__(ut_loc)
        logger.info("ReferencePointGroupMobility constructed: num_groups=%d deviation_radius=%.2f "
                   "cluster_mobility_mode=%s", num_groups, deviation_radius, cluster_mobility_mode)

    def _next_waypoint_idx(self, group_idx: int) -> int:
        """Select the next waypoint cyclically or from the Markov transition row."""
        old_idx = int(self.current_waypoint_idx[group_idx])
        if self.cluster_mobility_mode == "periodic":
            new_idx = (old_idx + 1) % self.num_waypoints
        else:
            probs = self.waypoint_transition_matrix[old_idx]
            new_idx = int(torch.multinomial(probs, 1, generator=self.generator).item())
        return new_idx

    def _transition_waypoint(self, group_idx: int) -> None:
        """Instant hotspot teleport for one "periodic"/"markov" group."""
        old_idx = int(self.current_waypoint_idx[group_idx])
        new_idx = self._next_waypoint_idx(group_idx)
        self.current_waypoint_idx[group_idx] = new_idx
        self.ref_xy[group_idx] = self.waypoints[group_idx, new_idx]
        self.hold_counter[group_idx] = 0
        logger.info("waypoint transition: step=%d cluster_id=%d old_waypoint=%d new_waypoint=%d cluster_center=%s",
                   self._step_count, group_idx, old_idx, new_idx, self.ref_xy[group_idx].tolist())

    def step(self) -> torch.Tensor:
        logger.function("ReferencePointGroupMobility.step start")
        self._step_count += 1

        # Advance reference points whose dwell has expired; mark their members for redraw.
        self.hold_counter += 1
        if self.cluster_mobility_mode == "random":
            due = self.hold_counter >= self.hold_duration
            for i in due.nonzero(as_tuple=True)[0].tolist():
                dest = self._sampler.valid_points(torch.zeros(1, 2, dtype=self.dtype, device=self.device),
                                                  self.topo.default_drop_radius)
                self.ref_xy[i] = dest[0]
                self.hold_counter[i] = 0
                self.hold_duration[i] = torch.randint(1, self.waypoint_hold_steps + 1, (1,),
                                                      generator=self.generator, device=self.device)[0]
                logger.info("waypoint transition: step=%d cluster_id=%d new_center=%s",
                           self._step_count, i, self.ref_xy[i].tolist())
        else:  # "periodic"/"markov"
            due = self.hold_counter >= self.waypoint_hold_steps
            for i in due.nonzero(as_tuple=True)[0].tolist():
                self._transition_waypoint(i)
        logger.debug("ReferencePointGroupMobility.step: ref_xy updated for %d groups", self.ref_xy.shape[0])

        # Redraw members of transitioning groups; random-walk the remaining members.
        ref_per_member = self.ref_xy[self.member_group_idx]
        member_due = due[self.member_group_idx]
        xy = torch.empty_like(self.ut_loc[:, :2])
        fresh_idx = member_due.nonzero(as_tuple=True)[0]
        if fresh_idx.numel() > 0:
            xy[fresh_idx] = self._sampler.valid_points(ref_per_member[fresh_idx], self.deviation_radius,
                                                       min_dist_from_site=self.topo.min_bs_ut_dist)
        walk_idx = (~member_due).nonzero(as_tuple=True)[0]
        if walk_idx.numel() > 0:
            xy[walk_idx] = self._sampler.walk_points(
                self.ut_loc[walk_idx, :2], ref_per_member[walk_idx], self.deviation_radius,
                self.member_walk_step, min_dist_from_site=self.topo.min_bs_ut_dist)

        self.ut_loc = torch.cat([xy, self._z], dim=-1)
        logger.function("ReferencePointGroupMobility.step end")
        return self.ut_loc


def build_sector_biased_transition_matrix(num_states: int, sector_bias, bias_strength: float) -> np.ndarray:
    """Build [num_bs, num_states, num_states] sector-specific transition matrices.

    Each row assigns bias_strength to the sector's preferred state and splits
    the remainder equally across other states, independent of the current state.

    :param sector_bias: [num_bs] preferred state indices.
    :param bias_strength: probability of the preferred state; 1/num_states
        gives a uniform distribution.
    """
    sector_bias = np.asarray(sector_bias, dtype=int)
    num_bs = len(sector_bias)
    other_prob = (1.0 - bias_strength) / (num_states - 1)
    matrix = np.full((num_bs, num_states, num_states), other_prob)
    for s in range(num_bs):
        matrix[s, :, sector_bias[s]] = bias_strength
    return matrix


class HotspotDemandMobility(MobilityModel):
    """Move persistent clusters through per-sector near/mid/far demand states.

    Each sector holds num_clusters_per_sector clusters. Demand-state rows give
    near/mid/far cluster counts. States advance every hotspot_hold_steps using
    independent Markov draws or periodic cycles with staggered initial states.

    At each transition, randomized network-wide matching assigns clusters to
    their current sector or a cross-site neighbor while preserving sector
    capacity. Clusters receive region labels from the new demand state, fresh
    reference points, and redrawn members. Between transitions, members take
    small random steps around fixed reference points.

    :ivar cluster_sector: [num_clusters] current sector indices.
    :ivar cluster_type: [num_clusters] near/mid/far labels.
    :ivar ref_xy: [num_clusters, 2] current reference points.
    :ivar _state_idx: [num_bs] current demand-state indices.
    """

    def __init__(self, topo, generator, num_clusters_per_sector: int, num_ues_per_cluster,
                ut_height: float, deviation_radius: float, member_walk_step: float,
                hotspot_hold_steps: int, demand_states, state_transition_mode: str = "markov",
                transition_matrix=None, dtype=None, device=None, deviation_radius_tangential: float = None):
        """Configure hotspot geometry and demand-state transitions.

        :param deviation_radius: radial member-scatter semi-axis [m].
        :param deviation_radius_tangential: tangential semi-axis [m]; defaults to
            deviation_radius for circular scatter.
        :param demand_states: [num_states, 3] near/mid/far cluster counts; each row
            sums to num_clusters_per_sector.
        :param state_transition_mode: "markov" or "periodic".
        :param transition_matrix: row-stochastic [num_states, num_states] shared
            matrix or [num_bs, num_states, num_states] per-sector matrices.
            Defaults to uniform; ignored in periodic mode.
        """
        assert state_transition_mode in ("markov", "periodic"), \
            "state_transition_mode must be 'markov' or 'periodic'"
        dtype = dtype if dtype is not None else topo.bs_loc.dtype
        device = device if device is not None else topo.bs_loc.device
        self.dtype, self.device, self.generator = dtype, device, generator
        self.topo = topo
        self._sampler = UeDropper(topo, dtype, device, generator)
        self.deviation_radius = deviation_radius
        self.deviation_radius_tangential = (deviation_radius_tangential if deviation_radius_tangential is not None
                                            else deviation_radius)
        self.member_walk_step = member_walk_step
        self.hotspot_hold_steps = hotspot_hold_steps
        self.state_transition_mode = state_transition_mode
        # Expose the family/submode name for logging and visualization.
        self.cluster_mobility_mode = f"hotspot_demand-{state_transition_mode}"

        demand_states = np.asarray(demand_states, dtype=int)
        num_region_types = len(_HOTSPOT_REGION_TYPES)
        assert demand_states.ndim == 2 and demand_states.shape[1] == num_region_types, \
            f"demand_states must be [num_states, {num_region_types}] {_HOTSPOT_REGION_TYPES}"
        assert np.all(demand_states.sum(axis=1) == num_clusters_per_sector), \
            f"every demand_states row must sum to num_clusters_per_sector ({num_clusters_per_sector})"
        self.demand_states = demand_states
        self.num_states = demand_states.shape[0]

        if state_transition_mode == "markov":
            if transition_matrix is None:
                transition_matrix = np.full((self.num_states, self.num_states), 1.0 / self.num_states)
            matrix = torch.as_tensor(transition_matrix, dtype=torch.float64, device=self.device)
            if matrix.dim() == 3:
                # Per-sector matrices allow different long-run demand distributions.
                assert matrix.shape == (topo.num_bs, self.num_states, self.num_states), \
                    (f"per-sector transition_matrix must be {topo.num_bs}x{self.num_states}x"
                     f"{self.num_states}, got {tuple(matrix.shape)}")
                row_sums = matrix.sum(dim=2)
            else:
                assert matrix.shape == (self.num_states, self.num_states), \
                    f"transition_matrix must be {self.num_states}x{self.num_states}, got {tuple(matrix.shape)}"
                row_sums = matrix.sum(dim=1)
            assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6), \
                "transition_matrix rows must each sum to 1"
            self.transition_matrix = matrix

        self._step_count = 0
        self.transitioned_this_step = False
        self.num_clusters_per_sector = num_clusters_per_sector
        num_bs = topo.num_bs
        num_clusters = num_bs * num_clusters_per_sector
        self.num_clusters = num_clusters

        # Initialize neighboring sectors in different states using randomized greedy coloring.
        # At least max_degree + 1 states guarantees an available color at every step.
        neighbor_ids_np = topo.neighbor_ids
        max_degree = int((neighbor_ids_np >= 0).sum(axis=1).max()) if num_bs > 0 else 0
        assert self.num_states >= max_degree + 1, (
            f"demand_states needs at least {max_degree + 1} states to guarantee a valid "
            f"starting-phase coloring for this topology's own max sector degree "
            f"({max_degree}), got {self.num_states}")
        order = torch.randperm(num_bs, generator=self.generator, device=self.device).cpu().numpy()
        state_idx = np.full(num_bs, -1, dtype=int)
        for s in order:
            used = {int(state_idx[n]) for n in neighbor_ids_np[s] if n >= 0 and state_idx[n] >= 0}
            available = [c for c in range(self.num_states) if c not in used]
            # Randomize the available color to vary initial states across seeds.
            pick = int(torch.randint(len(available), (1,), generator=self.generator, device=self.device).item())
            state_idx[s] = available[pick]
        self._state_idx = state_idx

        self.cluster_sector = np.repeat(np.arange(num_bs), num_clusters_per_sector)
        counts_per_sector = demand_states[self._state_idx]  # [num_bs, 3]
        self.cluster_type = np.concatenate(
            [np.repeat(np.array(_HOTSPOT_REGION_TYPES, dtype=object), counts_per_sector[s])
             for s in range(num_bs)])

        self.ref_xy = self._sample_all_ref_points(self.cluster_sector, self.cluster_type)
        ref_xy_list = self.ref_xy.tolist()
        ut_loc, member_group_idx = self._sampler.clustered(
            ref_xy_list, num_ues_per_cluster, deviation_radius, ut_height,
            cluster_sector=self.cluster_sector, tangential_radius=self.deviation_radius_tangential)
        self.member_group_idx = member_group_idx
        self._z = ut_loc[:, 2:3].clone()

        super().__init__(ut_loc)
        # Report uniform member counts directly, otherwise report their range.
        if isinstance(num_ues_per_cluster, int):
            ues_desc = str(num_ues_per_cluster)
        else:
            ues_lo, ues_hi = min(num_ues_per_cluster), max(num_ues_per_cluster)
            ues_desc = str(ues_lo) if ues_lo == ues_hi else f"{ues_lo}-{ues_hi}"
        logger.info("HotspotDemandMobility constructed: num_bs=%d num_clusters_per_sector=%d "
                   "num_ues_per_cluster=%s num_clusters=%d hotspot_hold_steps=%d num_states=%d "
                   "(per-sector independent Markov chains)",
                   num_bs, num_clusters_per_sector, ues_desc, num_clusters,
                   hotspot_hold_steps, demand_states.shape[0])

    def _draw_next_states(self, current_idx: np.ndarray) -> np.ndarray:
        """Sample each sector's next state from its shared or sector-specific transition row."""
        current_idx_t = torch.as_tensor(current_idx, device=self.device)
        if self.transition_matrix.dim() == 3:
            sector_idx_t = torch.arange(len(current_idx), device=self.device)
            probs = self.transition_matrix[sector_idx_t, current_idx_t]  # [num_bs, num_states]
        else:
            probs = self.transition_matrix[current_idx_t]  # [num_bs, num_states]
        return torch.multinomial(probs, 1, generator=self.generator).squeeze(-1).cpu().numpy()

    def _advance_periodic_states(self, current_idx: np.ndarray) -> np.ndarray:
        """Advance each sector cyclically, preserving the initial relative phase offsets."""
        return (current_idx + 1) % self.num_states

    def _sample_all_ref_points(self, cluster_sector: np.ndarray, cluster_type: np.ndarray) -> torch.Tensor:
        """Sample fresh cluster reference points, batched by sector and region type."""
        ref_xy = torch.zeros(self.num_clusters, 2, dtype=self.dtype, device=self.device)
        for s in range(self.topo.num_bs):
            for region_type in _HOTSPOT_REGION_TYPES:
                idx = np.where((cluster_sector == s) & (cluster_type == region_type))[0]
                if idx.size == 0:
                    continue
                ref_xy[idx] = self._sampler.hotspot_region_points(
                    s, region_type, idx.size, self.deviation_radius,
                    tangential_radius=self.deviation_radius_tangential)
        return ref_xy

    def _match_clusters_to_sectors(self) -> np.ndarray:
        """Match clusters to sector slots with randomized bipartite assignment.

        Each cluster can stay in its current sector or move to a neighbor. Solving
        network-wide preserves exactly num_clusters_per_sector slots per sector.

        :output: [num_clusters] new sector indices.
        """
        num_bs = self.topo.num_bs
        k = self.num_clusters_per_sector
        n = self.num_clusters
        neighbor_ids = self.topo.neighbor_ids  # [num_bs, max_neighbors], -1-padded

        eligible_sector = np.zeros((n, num_bs), dtype=bool)
        for c in range(n):
            s0 = self.cluster_sector[c]
            eligible_sector[c, s0] = True
            nbrs = neighbor_ids[s0]
            eligible_sector[c, nbrs[nbrs >= 0]] = True
        slot_sector = np.repeat(np.arange(num_bs), k)  # [n] -- slot j belongs to sector j//k
        eligible = eligible_sector[:, slot_sector]  # [n, n]

        # Use the shared environment generator for reproducible assignment costs.
        cost = torch.rand(n, n, generator=self.generator, dtype=torch.float64, device=self.device).cpu().numpy()
        big = 1e6
        cost = np.where(eligible, cost, big)
        row_ind, col_ind = linear_sum_assignment(cost)
        assignment = np.empty(n, dtype=int)
        assignment[row_ind] = col_ind

        bad = np.where(cost[np.arange(n), assignment] >= big / 2)[0]
        if bad.size > 0:
            raise RuntimeError(
                f"HotspotDemandMobility: no feasible cluster-to-sector reassignment found for "
                f"{bad.size} cluster(s) {bad.tolist()} (current sectors "
                f"{self.cluster_sector[bad].tolist()}) -- this should be structurally impossible "
                "(every sector always holds exactly num_clusters_per_sector clusters, so 'stay put' "
                "is always feasible), so this points at a real bug in neighbor_ids/eligibility "
                "construction, not a config tuning issue."
            )
        return slot_sector[assignment]

    def _assign_types_within_sector(self, new_sector: np.ndarray, counts_per_sector: np.ndarray) -> np.ndarray:
        """Shuffle each sector's clusters and assign its requested region counts.

        :param counts_per_sector: [num_bs, len(_HOTSPOT_REGION_TYPES)] counts.
        """
        new_type = np.empty(self.num_clusters, dtype=object)
        for s in range(self.topo.num_bs):
            idx = np.where(new_sector == s)[0]
            type_pattern = np.repeat(np.array(_HOTSPOT_REGION_TYPES, dtype=object), counts_per_sector[s])
            perm = torch.randperm(idx.size, generator=self.generator, device=self.device).cpu().numpy()
            new_type[idx[perm]] = type_pattern
        return new_type

    def _member_radial_dir(self) -> torch.Tensor:
        """Return [num_ut, 2] unit vectors from each member's home site to its reference point.

        These orient the radial axes of member-scatter ellipses.
        """
        site_xy = self.topo.bs_loc[0, :, :2].to(dtype=self.dtype, device=self.device)  # [num_bs, 2]
        sector_per_member = torch.as_tensor(self.cluster_sector, device=self.device)[self.member_group_idx]
        site_per_member = site_xy[sector_per_member]
        radial_vec = self.ref_xy[self.member_group_idx] - site_per_member
        return radial_vec / radial_vec.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def step(self) -> torch.Tensor:
        logger.function("HotspotDemandMobility.step start")
        self._step_count += 1
        due = (self._step_count % self.hotspot_hold_steps == 0)
        # Expose transitions so the engine can refresh cluster-based anchor assignments.
        self.transitioned_this_step = due

        if due:
            self._state_idx = (self._draw_next_states(self._state_idx) if self.state_transition_mode == "markov"
                              else self._advance_periodic_states(self._state_idx))
            counts_per_sector = self.demand_states[self._state_idx]  # [num_bs, 3]
            new_sector = self._match_clusters_to_sectors()
            new_type = self._assign_types_within_sector(new_sector, counts_per_sector)
            self.cluster_sector, self.cluster_type = new_sector, new_type
            self.ref_xy = self._sample_all_ref_points(new_sector, new_type)
            logger.debug("HotspotDemandMobility.step: transitioned to per-sector state_idx=%s",
                        self._state_idx.tolist())
            radial_dir = self._member_radial_dir()
            xy = self._sampler.valid_points(self.ref_xy[self.member_group_idx], self.deviation_radius,
                                            min_dist_from_site=float(self.topo.min_bs_ut_dist),
                                            radial_dir=radial_dir, tangential_radius=self.deviation_radius_tangential)
        else:
            radial_dir = self._member_radial_dir()
            xy = self._sampler.walk_points(
                self.ut_loc[:, :2], self.ref_xy[self.member_group_idx], self.deviation_radius,
                self.member_walk_step, min_dist_from_site=float(self.topo.min_bs_ut_dist),
                radial_dir=radial_dir, tangential_radius=self.deviation_radius_tangential)

        self.ut_loc = torch.cat([xy, self._z], dim=-1)
        logger.function("HotspotDemandMobility.step end")
        return self.ut_loc
