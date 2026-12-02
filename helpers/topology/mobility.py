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


class HotspotDemandMobility(MobilityModel):
    """Move persistent clusters through per-sector near/mid/far demand states.

    Each sector holds num_clusters_per_sector clusters. Demand-state rows give
    near/mid/far cluster counts. States advance every hotspot_hold_steps using
    independent Markov draws or periodic cycles with staggered initial states.

    At each transition, randomized network-wide matching assigns clusters to
    their current sector or a cross-site neighbor while preserving sector
    capacity. Clusters receive region labels from the new demand state, an
    exact-count indoor/outdoor label (independent of region type), fresh
    reference points honoring both, and redrawn members. Between transitions,
    members take small random steps around fixed reference points.

    :ivar cluster_sector: [num_clusters] current sector indices.
    :ivar cluster_type: [num_clusters] near/mid/far labels.
    :ivar cluster_is_indoor: [num_clusters] bool, re-evaluated every transition
        against topo's indoor/outdoor LUT at the cluster's new reference point.
    :ivar ref_xy: [num_clusters, 2] current reference points.
    :ivar _state_idx: [num_bs] current demand-state indices.
    """

    def __init__(self, topo, generator, num_clusters_per_sector: int, num_ues_per_cluster,
                ut_height: float, deviation_radius: float, member_walk_step: float,
                hotspot_hold_steps: int, demand_states, outdoor_ratio: float,
                state_transition_mode: str = "markov",
                transition_matrix=None, dtype=None, device=None, deviation_radius_tangential: float = None,
                near_far_cutoffs: tuple = None, mid_always_outdoor: bool = True):
        """Configure hotspot geometry and demand-state transitions.

        :param deviation_radius: radial member-scatter semi-axis [m].
        :param deviation_radius_tangential: tangential semi-axis [m]; defaults to
            deviation_radius for circular scatter.
        :param near_far_cutoffs: (near_dist_m, far_dist_m), required; see
            UeDropper.hotspot_region_points's own docstring.
        :param demand_states: [num_states, 3] near/mid/far cluster counts; each row
            sums to num_clusters_per_sector.
        :param outdoor_ratio: target fraction of clusters outdoor per sector, exact-count
            assigned (see _assign_indoor_within_sector) and re-evaluated at every jump
            against topo's indoor/outdoor blocks (topo.block_label), independent of
            near/mid/far region-type assignment.
        :param mid_always_outdoor: True forces each sector's mid cluster outdoor; False shuffles the
            outdoor slots over all of a sector's clusters (pre-2026-11-29 behavior).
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
        assert near_far_cutoffs is not None, "near_far_cutoffs (near_dist_m, far_dist_m) is required"
        self.near_far_cutoffs = near_far_cutoffs
        self.member_walk_step = member_walk_step
        self.hotspot_hold_steps = hotspot_hold_steps
        self.outdoor_ratio = outdoor_ratio
        self.mid_always_outdoor = mid_always_outdoor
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
        self.cluster_is_indoor = self._assign_indoor_within_sector(self.cluster_sector, self.cluster_type)

        self.ref_xy = self._sample_all_ref_points(self.cluster_sector, self.cluster_type, self.cluster_is_indoor)
        ref_xy_list = self.ref_xy.tolist()
        ut_loc, member_group_idx = self._sampler.clustered(
            ref_xy_list, num_ues_per_cluster, deviation_radius, ut_height,
            cluster_sector=self.cluster_sector, tangential_radius=self.deviation_radius_tangential)
        self.member_group_idx = member_group_idx
        self._z = ut_loc[:, 2:3].clone()

        super().__init__(ut_loc)
        # Initial placement must not put two UEs on the same spot (singular correlation matrix).
        _xy0 = ut_loc[:, :2]
        _d0 = torch.cdist(_xy0, _xy0)
        _d0.fill_diagonal_(float("inf"))
        if bool((_d0 < 1e-6).any()):
            _p = (_d0 < 1e-6).nonzero()[0].tolist()
            raise RuntimeError(f"initial placement: co-located UEs {_p[0]} and {_p[1]} at {_xy0[_p[0]].tolist()}")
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

    def _sample_all_ref_points(self, cluster_sector: np.ndarray, cluster_type: np.ndarray,
                               cluster_is_indoor: np.ndarray) -> torch.Tensor:
        """Sample fresh cluster reference points, batched by sector, region type, and
        indoor/outdoor label (so each reference point's location honors both)."""
        ref_xy = torch.zeros(self.num_clusters, 2, dtype=self.dtype, device=self.device)
        for s in range(self.topo.num_bs):
            for region_type in _HOTSPOT_REGION_TYPES:
                for want_indoor in (True, False):
                    idx = np.where((cluster_sector == s) & (cluster_type == region_type)
                                   & (cluster_is_indoor == want_indoor))[0]
                    if idx.size == 0:
                        continue
                    ref_xy[idx] = self._sampler.hotspot_region_points(
                        s, region_type, idx.size, self.deviation_radius,
                        tangential_radius=self.deviation_radius_tangential, want_indoor=want_indoor,
                        near_far_cutoffs=self.near_far_cutoffs)
        # A cluster's flag follows the building block its centre actually landed in.
        cluster_is_indoor[:] = self.topo.block_label(ref_xy.detach().cpu().numpy()[:, :2])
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

    def _assign_indoor_within_sector(self, new_sector: np.ndarray, new_type: np.ndarray) -> np.ndarray:
        """Assign each sector's exact outdoor count (outdoor_ratio of its clusters).

        Mid clusters are always outdoor. The remaining outdoor slots go to randomly chosen
        near/far clusters; the rest are indoor. The actual location (hence real indoor/outdoor
        LUT label) is realized afterward by _sample_all_ref_points's want_indoor-filtered sampling.
        With mid_always_outdoor False, the outdoor slots are shuffled over all of the sector's clusters.
        """
        if not self.mid_always_outdoor:
            return self._assign_indoor_within_sector_shuffled(new_sector)
        new_is_indoor = np.ones(self.num_clusters, dtype=bool)
        for s in range(self.topo.num_bs):
            idx = np.where(new_sector == s)[0]
            num_outdoor = idx.size - int(round(idx.size * (1.0 - self.outdoor_ratio)))
            mid = idx[new_type[idx] == "mid"]
            others = idx[new_type[idx] != "mid"]
            assert mid.size <= num_outdoor, \
                f"sector {s}: {mid.size} mid clusters but only {num_outdoor} outdoor slots"
            new_is_indoor[mid] = False
            perm = torch.randperm(others.size, generator=self.generator, device=self.device).cpu().numpy()
            new_is_indoor[others[perm[:num_outdoor - mid.size]]] = False
        return new_is_indoor

    def _assign_indoor_within_sector_shuffled(self, new_sector: np.ndarray) -> np.ndarray:
        """Shuffle each sector's clusters and assign its exact indoor/outdoor count, ignoring region type."""
        new_is_indoor = np.empty(self.num_clusters, dtype=bool)
        for s in range(self.topo.num_bs):
            idx = np.where(new_sector == s)[0]
            num_indoor = int(round(idx.size * (1.0 - self.outdoor_ratio)))
            indoor_pattern = np.concatenate([np.ones(num_indoor, dtype=bool),
                                             np.zeros(idx.size - num_indoor, dtype=bool)])
            perm = torch.randperm(idx.size, generator=self.generator, device=self.device).cpu().numpy()
            new_is_indoor[idx[perm]] = indoor_pattern
        return new_is_indoor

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
            new_is_indoor = self._assign_indoor_within_sector(new_sector, new_type)
            self.cluster_sector, self.cluster_type, self.cluster_is_indoor = new_sector, new_type, new_is_indoor
            self.ref_xy = self._sample_all_ref_points(new_sector, new_type, new_is_indoor)
            logger.debug("HotspotDemandMobility.step: transitioned to per-sector state_idx=%s",
                        self._state_idx.tolist())
            radial_dir = self._member_radial_dir()
            xy = self._sampler.valid_points(self.ref_xy[self.member_group_idx], self.deviation_radius,
                                            min_dist_from_site=float(self.topo.min_bs_ut_dist),
                                            radial_dir=radial_dir, tangential_radius=self.deviation_radius_tangential, keep_in_block=True)
        else:
            radial_dir = self._member_radial_dir()
            xy = self._sampler.walk_points(
                self.ut_loc[:, :2], self.ref_xy[self.member_group_idx], self.deviation_radius,
                self.member_walk_step, min_dist_from_site=float(self.topo.min_bs_ut_dist),
                radial_dir=radial_dir, tangential_radius=self.deviation_radius_tangential, keep_in_block=True)

        # Co-located UEs make the spatial correlation matrix singular: redraw the later UE of each pair
        # from its own cluster until no two UEs share a position.
        ref_per_member = self.ref_xy[self.member_group_idx]
        for _ in range(50):
            d = torch.cdist(xy, xy)
            d.fill_diagonal_(float("inf"))
            pairs = (d < 1e-6).nonzero()
            if pairs.numel() == 0:
                break
            redo = torch.unique(pairs[:, 1])
            xy[redo] = self._sampler.valid_points(
                ref_per_member[redo], self.deviation_radius,
                min_dist_from_site=float(self.topo.min_bs_ut_dist),
                radial_dir=radial_dir[redo], tangential_radius=self.deviation_radius_tangential, keep_in_block=True)
        else:
            raise RuntimeError("could not separate co-located UEs after 50 redraw rounds")
        self.ut_loc = torch.cat([xy, self._z], dim=-1)
        logger.function("HotspotDemandMobility.step end")
        return self.ut_loc

