"""Occupancy/SINR accumulation over a location-to-region map, at any granularity,
plus the network coverage reward (a separate, region-independent concern).

RegionInfoProvider is the single accumulate()/compute() class for all granularities:
near/mid/far (3 regions), polar bins (radial x azimuthal), or individual tiles (the
finest granularity -- one region per fine-grid cell). The map itself is built once,
at construction, by one of the build_*_map() functions below; the provider doesn't
care which. A "neighbor" aggregate for a coarser state is just another instance
built from a coarser map (e.g. near/mid/far) over the same measurements -- there's
no separate neighbor-specific code path.

CoverageRewardTracker is independent of any region map or anchor status: it counts
every geographically resolved UE and returns the network coverage ratio as reward.

classify_non_anchor_regions() infers a non-anchor UE's near/far region from an
idealized radio map (per-sector RSRP/SINR profiles built from ground truth) when
algorithms.drl.non_anchor_region_handling == "radio_map" -- its output feeds
RegionInfoProvider.accumulate() as region_idx_override.

Call accumulate() then compute() for each measurement; compute() resets counters.
"""

import numpy as np

NEAR_MID_FAR_REGION_NAMES = ("near", "mid", "far")


def build_near_mid_far_map(near_mask: np.ndarray, mid_mask: np.ndarray) -> tuple:
    """Flat near/mid/far map shared across all sectors (grids are rotationally
    equivalent). Cells outside near/mid fall back to far, with no separate
    validity gating -- matches the existing radial/SINR region calibration.

    :param near_mask, mid_mask: mutually exclusive [grid_n, grid_n] bool masks.
    :output: (cell_to_region [grid_n*grid_n] int, NEAR_MID_FAR_REGION_NAMES).
    """
    assert not (near_mask & mid_mask).any(), "near_mask/mid_mask must be mutually exclusive"
    near_flat, mid_flat = near_mask.reshape(-1), mid_mask.reshape(-1)
    cell_to_region = np.where(near_flat, 0, np.where(mid_flat, 1, 2))
    return cell_to_region, NEAR_MID_FAR_REGION_NAMES


def build_single_region_map(num_grid_cells: int) -> tuple:
    """Trivial one-region map: every resolved UE counts, regardless of location.

    Used as the polar state's neighbor aggregate, matching its existing fallback
    for partitions without a literal far bin (no per-region filtering at all).
    """
    return np.zeros(num_grid_cells, dtype=int), ("all",)


def build_tile_map(topology, grid_points: np.ndarray, num_bs: int) -> tuple:
    """Per-sector dense tile index map, finest granularity (one region per cell).

    :param grid_points: [num_bs, grid_n*grid_n, 2] cell centers.
    :param topology: CellularTopology with hotspot_region_membership available.
    :output: (cell_to_region [num_bs, grid_n*grid_n] int, tile_names). -1 marks a
        cell outside the near/mid/far footprint (e.g. within min_bs_ut_dist);
        accumulate() drops those UEs rather than placing them in an invalid tile.
    """
    num_grid_cells = grid_points.shape[1]
    cell_to_region = np.full((num_bs, num_grid_cells), -1, dtype=int)
    valid_counts = []
    for s in range(num_bs):
        m = topology.hotspot_region_membership(s, grid_points[s])
        valid = m["near"] | m["mid"] | m["far"]
        idx = np.where(valid)[0]
        cell_to_region[s, idx] = np.arange(len(idx))
        valid_counts.append(len(idx))
    assert len(set(valid_counts)) == 1, (
        "build_tile_map assumes every sector has the same valid-tile count (true by "
        "construction -- identical rhombus geometry per sector, only boresight rotation differs) "
        f"-- got {valid_counts}")
    tile_names = tuple(f"tile_{i}" for i in range(valid_counts[0]))
    return cell_to_region, tile_names


class RegionInfoProvider:
    """Track per-region occupancy and SINR percentiles from one location-to-region map.

    :ivar cell_to_region: [num_bs, num_grid_cells] region index per sector's grid
        cell, -1 excluded. A map shared across sectors is broadcast to this shape.
    :ivar region_names: ordered region names.
    :ivar num_regions: len(region_names).
    """

    def __init__(self, num_bs: int, cell_to_region: np.ndarray, region_names: tuple):
        self.num_bs = num_bs
        cell_to_region = np.asarray(cell_to_region, dtype=int)
        if cell_to_region.ndim == 1:
            cell_to_region = np.broadcast_to(cell_to_region, (num_bs, cell_to_region.shape[0]))
        self.cell_to_region = cell_to_region
        self.region_names = tuple(region_names)
        self.num_regions = len(self.region_names)

        self.visit_count = np.zeros((num_bs, self.num_regions))
        # Raw SINR samples, pooled per (sector, region) until compute() reduces them.
        self._sinr_values = [[[] for _ in range(self.num_regions)] for _ in range(num_bs)]

    def accumulate(self, sector_idx_geo: np.ndarray, cell_idx: np.ndarray, sinr_db: np.ndarray,
                  inclusion_mask: np.ndarray = None, region_idx_override: np.ndarray = None) -> None:
        """Count each included UE once in its region and pool its SINR sample.

        :param sector_idx_geo: [num_ue] geographic sector indices; -1 is excluded.
        :param cell_idx: [num_ue] flat indices within geographic sector grids.
        :param sinr_db: [num_ue] measured SINR [dB].
        :param inclusion_mask: optional [num_ue] bool; False excludes the UE.
        :param region_idx_override: optional [num_ue] region indices replacing
            cell-derived labels for included UEs.
        """
        resolved = sector_idx_geo >= 0
        if inclusion_mask is not None:
            resolved = resolved & inclusion_mask
        sec = sector_idx_geo[resolved]
        sinr = sinr_db[resolved]
        reg = self.cell_to_region[sec, cell_idx[resolved]] if region_idx_override is None \
            else region_idx_override[resolved]

        valid = reg >= 0
        sec, reg, sinr = sec[valid], reg[valid], sinr[valid]
        np.add.at(self.visit_count, (sec, reg), 1.0)
        if sec.size > 0:
            pairs, inverse = np.unique(np.stack([sec, reg], axis=1), axis=0, return_inverse=True)
            for k, (s, r) in enumerate(pairs):
                self._sinr_values[s][r].extend(sinr[inverse == k].tolist())

    def compute(self) -> tuple:
        """Return per-region occupancy and SINR p25/p50/p75, then reset counters.

        Occupancy is a raw UE count; empty regions report zero SINR.

        :output: (occupancy, sinr_p25, sinr_p50, sinr_p75), each [num_bs, num_regions].
        """
        occupancy = self.visit_count.copy()
        self.visit_count[:] = 0.0

        sinr_p25 = np.zeros((self.num_bs, self.num_regions))
        sinr_p50 = np.zeros((self.num_bs, self.num_regions))
        sinr_p75 = np.zeros((self.num_bs, self.num_regions))
        for s in range(self.num_bs):
            for r in range(self.num_regions):
                vals = self._sinr_values[s][r]
                if vals:
                    sinr_p25[s, r], sinr_p50[s, r], sinr_p75[s, r] = np.percentile(vals, [25, 50, 75])
        self._sinr_values = [[[] for _ in range(self.num_regions)] for _ in range(self.num_bs)]

        return occupancy, sinr_p25, sinr_p50, sinr_p75


class CoverageRewardTracker:
    """Network coverage ratio reward, independent of any region map or anchor status.

    :ivar sector_visit_count: [num_bs] unfiltered geographic visit counts.
    :ivar sector_covered_count: [num_bs] covered-UE counts used for reward.
    """

    def __init__(self, num_bs: int, num_ut: int):
        self.num_bs = num_bs
        self.num_ut = num_ut
        self.sector_visit_count = np.zeros(num_bs)
        self.sector_covered_count = np.zeros(num_bs)

    def accumulate(self, sector_idx_geo: np.ndarray, covered_ue: np.ndarray) -> None:
        """Count every geographically resolved UE, regardless of anchor status."""
        resolved = sector_idx_geo >= 0
        np.add.at(self.sector_visit_count, sector_idx_geo[resolved], 1.0)
        np.add.at(self.sector_covered_count, sector_idx_geo[resolved], covered_ue[resolved].astype(float))

    def compute(self, closes: np.ndarray) -> np.ndarray:
        """Return network coverage ratio reward for closing sectors, then reset.

        :param closes: [num_bs] bool; sectors whose reward is updated this call.
        :output: [num_bs] reward; NaN for non-closing sectors or with no visits yet.
        """
        reward = np.full(self.num_bs, np.nan)
        if self.sector_visit_count.sum() > 0:
            reward[closes] = self.sector_covered_count.sum() / self.num_ut
        self.sector_visit_count[:] = 0.0
        self.sector_covered_count[:] = 0.0
        return reward


def classify_non_anchor_regions(sector_idx: np.ndarray, cell_idx: np.ndarray, rsrp_db: np.ndarray,
                                sinr_db: np.ndarray, location_reporting_mask: np.ndarray,
                                cell_to_region: np.ndarray, region_names: tuple, num_bs: int) -> np.ndarray:
    """Assign non-anchor UEs to near or far using an idealized radio map.

    Anchors keep their known regions. For each sector, estimate near/far RSRP
    and SINR means and standard deviations from all ground-truth UEs, then
    choose the smallest squared standardized distance. Mid is not a candidate
    for non-anchors. Insufficient calibration data defaults to near.

    :param sector_idx, cell_idx: [num_ue] geographic sector/cell assignments.
    :param rsrp_db, sinr_db: [num_ue] measured RSRP [dBm] and SINR [dB].
    :param location_reporting_mask: [num_ue] True for anchors (location known).
    :param cell_to_region: [num_grid_cells] flat near/mid/far map, shared across
        sectors (e.g. RegionInfoProvider.cell_to_region[0]).
    :param region_names: region names for cell_to_region; must include "near"/"far".
    :param num_bs: sector count.
    :output: [num_ue] region index, anchors unchanged, non-anchors classified.
    """
    region_idx = cell_to_region[np.clip(cell_idx, 0, len(cell_to_region) - 1)].copy()

    non_reporting = ~location_reporting_mask
    if not non_reporting.any():
        return region_idx

    near_idx = region_names.index("near")
    far_idx = region_names.index("far")
    safe_sector_idx = np.clip(sector_idx, 0, num_bs - 1)

    for s in range(num_bs):
        own = safe_sector_idx == s
        own_nonreport = own & non_reporting
        if not own_nonreport.any():
            continue
        own_region = region_idx[own]
        own_rsrp, own_sinr = rsrp_db[own], sinr_db[own]
        near_mask, far_mask = own_region == near_idx, own_region == far_idx
        if near_mask.sum() < 2 or far_mask.sum() < 2:
            # Insufficient calibration data: default to near.
            region_idx[own_nonreport] = near_idx
            continue
        near_rsrp_mean, near_rsrp_std = own_rsrp[near_mask].mean(), max(own_rsrp[near_mask].std(), 1e-3)
        near_sinr_mean, near_sinr_std = own_sinr[near_mask].mean(), max(own_sinr[near_mask].std(), 1e-3)
        far_rsrp_mean, far_rsrp_std = own_rsrp[far_mask].mean(), max(own_rsrp[far_mask].std(), 1e-3)
        far_sinr_mean, far_sinr_std = own_sinr[far_mask].mean(), max(own_sinr[far_mask].std(), 1e-3)

        rsrp_q, sinr_q = rsrp_db[own_nonreport], sinr_db[own_nonreport]
        dist2_near = ((rsrp_q - near_rsrp_mean) / near_rsrp_std) ** 2 + \
                    ((sinr_q - near_sinr_mean) / near_sinr_std) ** 2
        dist2_far = ((rsrp_q - far_rsrp_mean) / far_rsrp_std) ** 2 + \
                   ((sinr_q - far_sinr_mean) / far_sinr_std) ** 2
        region_idx[own_nonreport] = np.where(dist2_near <= dist2_far, near_idx, far_idx)
    return region_idx
