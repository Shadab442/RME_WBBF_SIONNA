"""Environment-policy interface for observation layouts, rewards, and tilt indices."""

import logging

import numpy as np

from helpers.utils import get_logger

logger = get_logger(__name__)

_REGION_STATE_TYPES = ("region_aligned",)
_CELL_STATE_TYPES = ("cell_aligned",)
_MEASUREMENT_ONLY_STATE_TYPES = ("measurement_only",)
_GLOBAL_REWARD_TYPES = ("global",)
_DELTA_REWARD_TYPES = ("delta_covered",)


_NUM_NEIGHBOR_SLOTS = 2

# Feature labels must match the percentiles computed by RegionInfoProvider.
_SINR_PERCENTILES = (25, 50, 75)

# Fixed, threshold-centered range (not calibrated): symmetric +/-5 dB around the
# 0 dB coverage threshold.
_SINR_MIN_DB = -5.0
_SINR_MAX_DB = 5.0


def _normalize_sinr(sinr_db, raw_occupancy=None):
    """Fixed min-max normalize to [0, 1]; keep empty regions at the 0 sentinel."""
    normalized = np.clip((sinr_db - _SINR_MIN_DB) / (_SINR_MAX_DB - _SINR_MIN_DB), 0.0, 1.0)
    if raw_occupancy is not None:
        normalized = np.where(raw_occupancy > 0, normalized, 0.0)
    return normalized


def _normalize_occupancy(occupancy, totals=None):
    """Normalize counts to a within-sector ratio; safe-divide zero totals to zero."""
    if totals is None:
        totals = occupancy.sum(axis=1)
    safe_totals = np.where(totals > 0, totals, 1.0)
    if occupancy.ndim == 2:
        return np.where((totals > 0)[:, None], occupancy / safe_totals[:, None], 0.0)
    return np.where(totals > 0, occupancy / safe_totals, 0.0)


def _region_state_width(num_own_regions, include_tilt, include_all_ue_sinr=False):
    """Return the region_aligned state width (+3 all-UE SINR percentile columns if requested)."""
    extra = 3 if include_all_ue_sinr else 0
    if include_tilt:
        return 4 * num_own_regions + 1 + 3 * _NUM_NEIGHBOR_SLOTS + extra
    return 4 * num_own_regions + 2 * _NUM_NEIGHBOR_SLOTS + extra


def compute_region_state(own_tilt_norm, own_occupancy,
                         own_sinr_p25, own_sinr_p50, own_sinr_p75,
                         all_occupancy, all_sinr_p50, neighbor_ids, include_tilt: bool = True,
                         all_ue_sinr=None):
    """Build region features followed by own tilt and two neighbor slots.

    Columns contain own occupancy, SINR p25/p50/p75, own tilt, then neighbor
    occupancy, median SINR, and tilt grouped by statistic. Counts are raw;
    missing neighbors are zero-padded.

    :param own_tilt_norm: [num_sectors] tilts normalized to [0, 1].
    :param own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75:
        [num_sectors, num_own_regions] own-region statistics.
    :param all_occupancy, all_sinr_p50: [num_sectors] coarse neighbor statistics
        supplied by the provider (far-region aggregates for the standard partition).
    :param neighbor_ids: [num_sectors, max_neighbors], padded with -1;
        use the first two valid entries.
    :param include_tilt: False drops own and neighbor tilt columns.
    :output: [num_sectors, width] per num_features_for. Occupancy is a
        within-sector ratio; SINR is fixed min-max normalized to [0, 1].
    """
    logger.function("compute_region_state start")
    num_sectors = len(own_tilt_norm)
    num_own_regions = own_occupancy.shape[1]
    sector_totals = own_occupancy.sum(axis=1)
    own_sinr_p25 = _normalize_sinr(own_sinr_p25, own_occupancy)
    own_sinr_p50 = _normalize_sinr(own_sinr_p50, own_occupancy)
    own_sinr_p75 = _normalize_sinr(own_sinr_p75, own_occupancy)
    all_sinr_p50 = _normalize_sinr(all_sinr_p50, all_occupancy)
    own_occupancy = _normalize_occupancy(own_occupancy, sector_totals)
    all_occupancy = _normalize_occupancy(all_occupancy, sector_totals)
    width = _region_state_width(num_own_regions, include_tilt, all_ue_sinr is not None)
    result = np.zeros((num_sectors, width))
    if all_ue_sinr is not None:
        # All-UE SINR percentiles (p25, p50, p75) of the sector, appended last; normalized like the others.
        # Mask by the count of UEs behind these percentiles, not by the anchor total.
        *extra_pcts, extra_count = all_ue_sinr
        extra_cols = np.stack([_normalize_sinr(v, extra_count) for v in extra_pcts], axis=1)
        result[:, width - 3:width] = extra_cols
    result[:, 0 * num_own_regions:1 * num_own_regions] = own_occupancy
    result[:, 1 * num_own_regions:2 * num_own_regions] = own_sinr_p25
    result[:, 2 * num_own_regions:3 * num_own_regions] = own_sinr_p50
    result[:, 3 * num_own_regions:4 * num_own_regions] = own_sinr_p75
    base = 4 * num_own_regions
    if include_tilt:
        result[:, base] = own_tilt_norm
        base += 1
    for s in range(num_sectors):
        nb = neighbor_ids[s]
        nb = nb[nb >= 0][:_NUM_NEIGHBOR_SLOTS]
        nb_valid = np.zeros(_NUM_NEIGHBOR_SLOTS, dtype=bool)
        nb_valid[:len(nb)] = True
        nb_safe = np.zeros(_NUM_NEIGHBOR_SLOTS, dtype=int)
        nb_safe[:len(nb)] = nb
        result[s, base:base + _NUM_NEIGHBOR_SLOTS] = np.where(nb_valid, all_occupancy[nb_safe], 0.0)
        result[s, base + _NUM_NEIGHBOR_SLOTS:base + 2 * _NUM_NEIGHBOR_SLOTS] = np.where(
            nb_valid, all_sinr_p50[nb_safe], 0.0)
        if include_tilt:
            result[s, base + 2 * _NUM_NEIGHBOR_SLOTS:base + 3 * _NUM_NEIGHBOR_SLOTS] = np.where(
                nb_valid, own_tilt_norm[nb_safe], 0.0)
    logger.debug("compute_region_state: shape=%s", result.shape)
    logger.function("compute_region_state end")
    return result


def compute_measurement_only_state(own_tilt_norm, own_sinr_p25, own_sinr_p50, own_sinr_p75,
                                   neighbor_sinr_p50, neighbor_ids, include_tilt: bool = True):
    """Build sector-wide SINR p25/p50/p75 and tilt, then two neighbor slots.

    :param own_tilt_norm: [num_sectors] tilts normalized to [0, 1].
    :param own_sinr_p25, own_sinr_p50, own_sinr_p75, neighbor_sinr_p50:
        [num_sectors] sector-wide SINR percentiles.
    :param neighbor_ids: [num_sectors, max_neighbors], padded with -1;
        use the first two valid entries.
    :param include_tilt: False drops own and neighbor tilt columns.
    :output: [num_sectors, 3 + 1 + 2*_NUM_NEIGHBOR_SLOTS], or 3 + _NUM_NEIGHBOR_SLOTS without tilt.
        SINR is fixed min-max normalized to [0, 1]; empty sectors stay at 0.
    """
    logger.function("compute_measurement_only_state start")
    num_sectors = len(own_tilt_norm)
    has_data = own_sinr_p50 != 0.0
    own_sinr_p25 = _normalize_sinr(own_sinr_p25, has_data)
    own_sinr_p50 = _normalize_sinr(own_sinr_p50, has_data)
    own_sinr_p75 = _normalize_sinr(own_sinr_p75, has_data)
    neighbor_sinr_p50 = _normalize_sinr(neighbor_sinr_p50, neighbor_sinr_p50 != 0.0)
    width = 3 + _NUM_NEIGHBOR_SLOTS + ((1 + _NUM_NEIGHBOR_SLOTS) if include_tilt else 0)
    result = np.zeros((num_sectors, width))
    result[:, 0], result[:, 1], result[:, 2] = own_sinr_p25, own_sinr_p50, own_sinr_p75
    base = 3
    if include_tilt:
        result[:, 3] = own_tilt_norm
        base = 4
    for s in range(num_sectors):
        nb = neighbor_ids[s]
        nb = nb[nb >= 0][:_NUM_NEIGHBOR_SLOTS]
        nb_valid = np.zeros(_NUM_NEIGHBOR_SLOTS, dtype=bool)
        nb_valid[:len(nb)] = True
        nb_safe = np.zeros(_NUM_NEIGHBOR_SLOTS, dtype=int)
        nb_safe[:len(nb)] = nb
        result[s, base:base + _NUM_NEIGHBOR_SLOTS] = np.where(nb_valid, neighbor_sinr_p50[nb_safe], 0.0)
        if include_tilt:
            result[s, base + _NUM_NEIGHBOR_SLOTS:base + 2 * _NUM_NEIGHBOR_SLOTS] = np.where(
                nb_valid, own_tilt_norm[nb_safe], 0.0)
    logger.debug("compute_measurement_only_state: shape=%s", result.shape)
    logger.function("compute_measurement_only_state end")
    return result


def compute_cell_state(own_tilt_norm, own_occupancy, own_sinr_p50, all_occupancy, all_sinr_p50, neighbor_ids):
    """Build cell occupancy, cell median SINR, own tilt, and neighbor features.

    Neighbor columns contain occupancy followed by median SINR for two slots;
    missing neighbors are zero-padded. Occupancy is a within-sector ratio; SINR
    is fixed min-max normalized to [0, 1], empty cells stay at the 0 sentinel.

    :param own_tilt_norm: [num_sectors] tilts normalized to [0, 1].
    :param own_occupancy, own_sinr_p50: [num_sectors, num_valid_cells].
    :param all_occupancy, all_sinr_p50: [num_sectors] coarse neighbor statistics.
    :param neighbor_ids: [num_sectors, max_neighbors], padded with -1;
        use the first two valid entries.
    :output: [num_sectors, 2*num_valid_cells + 1 + 2*_NUM_NEIGHBOR_SLOTS].
    """
    logger.function("compute_cell_state start")
    num_sectors = len(own_tilt_norm)
    num_valid_cells = own_occupancy.shape[1]
    sector_totals = own_occupancy.sum(axis=1)
    own_sinr_p50 = _normalize_sinr(own_sinr_p50, own_occupancy)
    all_sinr_p50 = _normalize_sinr(all_sinr_p50, all_occupancy)
    own_occupancy = _normalize_occupancy(own_occupancy, sector_totals)
    all_occupancy = _normalize_occupancy(all_occupancy, sector_totals)
    width = 2 * num_valid_cells + 1 + 2 * _NUM_NEIGHBOR_SLOTS
    result = np.zeros((num_sectors, width))
    result[:, 0:num_valid_cells] = own_occupancy
    result[:, num_valid_cells:2 * num_valid_cells] = own_sinr_p50
    result[:, 2 * num_valid_cells] = own_tilt_norm
    base = 2 * num_valid_cells + 1
    for s in range(num_sectors):
        nb = neighbor_ids[s]
        nb = nb[nb >= 0][:_NUM_NEIGHBOR_SLOTS]
        nb_valid = np.zeros(_NUM_NEIGHBOR_SLOTS, dtype=bool)
        nb_valid[:len(nb)] = True
        nb_safe = np.zeros(_NUM_NEIGHBOR_SLOTS, dtype=int)
        nb_safe[:len(nb)] = nb
        result[s, base:base + _NUM_NEIGHBOR_SLOTS] = np.where(nb_valid, all_occupancy[nb_safe], 0.0)
        result[s, base + _NUM_NEIGHBOR_SLOTS:base + 2 * _NUM_NEIGHBOR_SLOTS] = np.where(
            nb_valid, all_sinr_p50[nb_safe], 0.0)
    logger.debug("compute_cell_state: shape=%s", result.shape)
    logger.function("compute_cell_state end")
    return result


def cell_state_feature_names(num_valid_cells):
    """Return feature names in compute_cell_state column order."""
    names = [f"own_occupancy_cell{c}" for c in range(num_valid_cells)]
    names += [f"own_sinr_p50_cell{c}" for c in range(num_valid_cells)]
    names.append("own_tilt_norm")
    for stat in ("occupancy", "sinr_p50"):
        names += [f"neighbor{i}_{stat}" for i in range(_NUM_NEIGHBOR_SLOTS)]
    return names


def state_feature_names(num_own_regions, region_names, include_tilt: bool = True, include_all_ue_sinr: bool = False):
    """Return feature names in compute_region_state column order.

    region_names must contain num_own_regions entries.
    """
    if len(region_names) != num_own_regions:
        raise ValueError(
            f"region_names length {len(region_names)} != num_own_regions {num_own_regions}")
    names = [f"own_occupancy_{r}" for r in region_names]
    for p in _SINR_PERCENTILES:
        names += [f"own_sinr_p{p}_{r}" for r in region_names]
    if include_tilt:
        names.append("own_tilt_norm")
    neighbor_stats = ("occupancy", "sinr_p50", "tilt_norm") if include_tilt else ("occupancy", "sinr_p50")
    for stat in neighbor_stats:
        names += [f"neighbor{i}_{stat}" for i in range(_NUM_NEIGHBOR_SLOTS)]
    if include_all_ue_sinr:
        names += [f"all_ue_sinr_p{p}" for p in _SINR_PERCENTILES]
    return names


def measurement_only_state_feature_names(include_tilt: bool = True):
    """Return feature names in compute_measurement_only_state column order."""
    names = [f"own_sinr_p{p}" for p in _SINR_PERCENTILES]
    if include_tilt:
        names.append("own_tilt_norm")
    for stat in (("sinr_p50", "tilt_norm") if include_tilt else ("sinr_p50",)):
        names += [f"neighbor{i}_{stat}" for i in range(_NUM_NEIGHBOR_SLOTS)]
    return names


def num_features_for(state_type, num_own_regions=None, num_sectors=None, num_valid_cells=None,
                     include_tilt: bool = True, include_all_ue_sinr: bool = False):
    """Return the fixed per-sector width for the selected state representation.

    :param num_sectors: unused; retained for interface compatibility.
    :param num_own_regions: required for region_aligned.
    :param num_valid_cells: required for cell_aligned.
    :param include_tilt: region_aligned only; False drops tilt columns.
    """
    logger.function("num_features_for start: state_type=%s", state_type)
    if state_type in _REGION_STATE_TYPES:
        num_features = _region_state_width(num_own_regions, include_tilt, include_all_ue_sinr)
        logger.function("num_features_for end: num_features=%d", num_features)
        return num_features
    if state_type in _MEASUREMENT_ONLY_STATE_TYPES:
        num_features = 3 + _NUM_NEIGHBOR_SLOTS + ((1 + _NUM_NEIGHBOR_SLOTS) if include_tilt else 0)
        logger.function("num_features_for end: num_features=%d", num_features)
        return num_features
    if state_type in _CELL_STATE_TYPES:
        num_features = 2 * num_valid_cells + 1 + 2 * _NUM_NEIGHBOR_SLOTS
        logger.function("num_features_for end: num_features=%d", num_features)
        return num_features
    logger.warning("num_features_for: unknown state_type=%s", state_type)
    raise ValueError(f"Unknown state_type: {state_type!r}")


def compute_reward(reward_type, covered_count_per_sector):
    """Validate the reward type and return precomputed per-sector rewards.

    "global" is the network coverage ratio. "delta_covered" is the raw change
    in covered-UE count across a decision. Both are computed upstream; under
    synchronous scheduling the delta reflects all sectors' joint actions.

    :param covered_count_per_sector: [num_sectors] rewards; NaN for missing data.
    :output: [num_sectors] NumPy array.
    """
    logger.function("compute_reward start: reward_type=%s", reward_type)
    if reward_type in _GLOBAL_REWARD_TYPES or reward_type in _DELTA_REWARD_TYPES:
        if logger.isEnabledFor(logging.DEBUG):  # Avoid computing diagnostic statistics unless debug logging is enabled.
            logger.debug("compute_reward: mean reward=%.4f", np.nanmean(covered_count_per_sector))
        logger.function("compute_reward end: reward_type=%s", reward_type)
        return covered_count_per_sector
    logger.warning("compute_reward: unknown reward_type=%s", reward_type)
    raise ValueError(f"Unknown reward_type: {reward_type!r}")


def tilt_idx_to_deg(tilt_idx, downtilt_sweep_deg):
    """Map per-sector action indices to tilt angles [deg].

    :param tilt_idx: [num_sectors] integer indices.
    :param downtilt_sweep_deg: candidate tilt values [deg].
    :output: [num_sectors] tilt angles.
    """
    return np.asarray(downtilt_sweep_deg)[tilt_idx]
