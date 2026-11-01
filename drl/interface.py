"""Environment-policy interface for observation layouts, rewards, and tilt indices."""

import logging

import numpy as np

from helpers.utils import get_logger

logger = get_logger(__name__)

_REGION_STATE_TYPES = ("region_aligned",)
_CELL_STATE_TYPES = ("cell_aligned",)
_POLAR_REGIONAL_NEIGHBOR_STATE_TYPES = ("polar_region_neighbor",)
_GLOBAL_REWARD_TYPES = ("global",)
_DELTA_REWARD_TYPES = ("delta_covered",)


_NUM_NEIGHBOR_SLOTS = 2

# Feature labels must match the percentiles computed by RegionInfoProvider.
_SINR_PERCENTILES = (25, 50, 75)


def compute_region_state(own_tilt_norm, own_occupancy,
                         own_sinr_p25, own_sinr_p50, own_sinr_p75,
                         all_occupancy, all_sinr_p50, neighbor_ids):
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
    :output: [num_sectors, 4*num_own_regions + 1 + 3*_NUM_NEIGHBOR_SLOTS].
    """
    logger.function("compute_region_state start")
    num_sectors = len(own_tilt_norm)
    num_own_regions = own_occupancy.shape[1]
    width = 4 * num_own_regions + 1 + 3 * _NUM_NEIGHBOR_SLOTS
    result = np.zeros((num_sectors, width))
    result[:, 0 * num_own_regions:1 * num_own_regions] = own_occupancy
    result[:, 1 * num_own_regions:2 * num_own_regions] = own_sinr_p25
    result[:, 2 * num_own_regions:3 * num_own_regions] = own_sinr_p50
    result[:, 3 * num_own_regions:4 * num_own_regions] = own_sinr_p75
    result[:, 4 * num_own_regions] = own_tilt_norm
    base = 4 * num_own_regions + 1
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
        result[s, base + 2 * _NUM_NEIGHBOR_SLOTS:base + 3 * _NUM_NEIGHBOR_SLOTS] = np.where(
            nb_valid, own_tilt_norm[nb_safe], 0.0)
    logger.debug("compute_region_state: shape=%s", result.shape)
    logger.function("compute_region_state end")
    return result


def compute_cell_state(own_tilt_norm, own_occupancy, own_sinr_p50, all_occupancy, all_sinr_p50, neighbor_ids):
    """Build cell occupancy, cell median SINR, own tilt, and neighbor features.

    Neighbor columns contain occupancy followed by median SINR for two slots;
    missing neighbors are zero-padded. Counts are raw; empty-cell SINR is zero.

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


def compute_polar_regional_neighbor_state(own_tilt_norm, own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75,
                                          neighbor_region_occupancy, neighbor_region_sinr_p50, neighbor_ids):
    """Combine own polar-bin features with two neighbors' regional features.

    Own columns are occupancy, SINR p25/p50/p75, and tilt. Each neighbor slot
    contains regional occupancy, regional median SINR, and tilt; missing slots
    are zero-padded. Counts are raw.

    :param own_tilt_norm: [num_sectors] tilts normalized to [0, 1].
    :param own_occupancy, own_sinr_p25, own_sinr_p50, own_sinr_p75:
        [num_sectors, num_polar_bins].
    :param neighbor_region_occupancy, neighbor_region_sinr_p50:
        [num_sectors, num_own_regions] statistics for neighbor lookup.
    :param neighbor_ids: [num_sectors, max_neighbors], padded with -1.
    :output: [num_sectors, 4*num_polar_bins + 1
        + (2*num_own_regions + 1)*_NUM_NEIGHBOR_SLOTS].
    """
    logger.function("compute_polar_regional_neighbor_state start")
    num_sectors = len(own_tilt_norm)
    num_polar_bins = own_occupancy.shape[1]
    num_own_regions = neighbor_region_occupancy.shape[1]
    per_neighbor_width = 2 * num_own_regions + 1  # occupancy[3] + sinr_p50[3] + tilt[1]
    width = 4 * num_polar_bins + 1 + per_neighbor_width * _NUM_NEIGHBOR_SLOTS
    result = np.zeros((num_sectors, width))
    result[:, 0 * num_polar_bins:1 * num_polar_bins] = own_occupancy
    result[:, 1 * num_polar_bins:2 * num_polar_bins] = own_sinr_p25
    result[:, 2 * num_polar_bins:3 * num_polar_bins] = own_sinr_p50
    result[:, 3 * num_polar_bins:4 * num_polar_bins] = own_sinr_p75
    result[:, 4 * num_polar_bins] = own_tilt_norm
    base = 4 * num_polar_bins + 1
    for s in range(num_sectors):
        nb = neighbor_ids[s]
        nb = nb[nb >= 0][:_NUM_NEIGHBOR_SLOTS]
        nb_valid = np.zeros(_NUM_NEIGHBOR_SLOTS, dtype=bool)
        nb_valid[:len(nb)] = True
        nb_safe = np.zeros(_NUM_NEIGHBOR_SLOTS, dtype=int)
        nb_safe[:len(nb)] = nb
        for i in range(_NUM_NEIGHBOR_SLOTS):
            off = base + i * per_neighbor_width
            if not nb_valid[i]:
                continue
            result[s, off:off + num_own_regions] = neighbor_region_occupancy[nb_safe[i]]
            result[s, off + num_own_regions:off + 2 * num_own_regions] = neighbor_region_sinr_p50[nb_safe[i]]
            result[s, off + 2 * num_own_regions] = own_tilt_norm[nb_safe[i]]
    logger.debug("compute_polar_regional_neighbor_state: shape=%s", result.shape)
    logger.function("compute_polar_regional_neighbor_state end")
    return result


def polar_regional_neighbor_state_feature_names(num_polar_bins, polar_bin_names, num_own_regions, region_names):
    """Return feature names in compute_polar_regional_neighbor_state column order."""
    if len(polar_bin_names) != num_polar_bins:
        raise ValueError(f"polar_bin_names length {len(polar_bin_names)} != num_polar_bins {num_polar_bins}")
    if len(region_names) != num_own_regions:
        raise ValueError(f"region_names length {len(region_names)} != num_own_regions {num_own_regions}")
    names = [f"own_occupancy_{b}" for b in polar_bin_names]
    for p in _SINR_PERCENTILES:
        names += [f"own_sinr_p{p}_{b}" for b in polar_bin_names]
    names.append("own_tilt_norm")
    for i in range(_NUM_NEIGHBOR_SLOTS):
        names += [f"neighbor{i}_occupancy_{r}" for r in region_names]
        names += [f"neighbor{i}_sinr_p50_{r}" for r in region_names]
        names.append(f"neighbor{i}_tilt_norm")
    return names


def cell_state_feature_names(num_valid_cells):
    """Return feature names in compute_cell_state column order."""
    names = [f"own_occupancy_cell{c}" for c in range(num_valid_cells)]
    names += [f"own_sinr_p50_cell{c}" for c in range(num_valid_cells)]
    names.append("own_tilt_norm")
    for stat in ("occupancy", "sinr_p50"):
        names += [f"neighbor{i}_{stat}" for i in range(_NUM_NEIGHBOR_SLOTS)]
    return names


def state_feature_names(num_own_regions, region_names):
    """Return feature names in compute_region_state column order.

    region_names must contain num_own_regions entries.
    """
    if len(region_names) != num_own_regions:
        raise ValueError(
            f"region_names length {len(region_names)} != num_own_regions {num_own_regions}")
    names = [f"own_occupancy_{r}" for r in region_names]
    for p in _SINR_PERCENTILES:
        names += [f"own_sinr_p{p}_{r}" for r in region_names]
    names.append("own_tilt_norm")
    for stat in ("occupancy", "sinr_p50", "tilt_norm"):
        names += [f"neighbor{i}_{stat}" for i in range(_NUM_NEIGHBOR_SLOTS)]
    return names


def num_features_for(state_type, num_own_regions=None, num_sectors=None, num_valid_cells=None,
                     num_polar_bins=None):
    """Return the fixed per-sector width for the selected state representation.

    :param num_sectors: unused; retained for interface compatibility.
    :param num_own_regions: required for region_aligned and polar_region_neighbor.
    :param num_valid_cells: required for cell_aligned.
    :param num_polar_bins: required for both polar state types.
    """
    logger.function("num_features_for start: state_type=%s", state_type)
    if state_type == "polar_whole_neighbor":
        num_features = 4 * num_polar_bins + 1 + 3 * _NUM_NEIGHBOR_SLOTS
        logger.function("num_features_for end: num_features=%d", num_features)
        return num_features
    if state_type in _REGION_STATE_TYPES:
        num_features = 4 * num_own_regions + 1 + 3 * _NUM_NEIGHBOR_SLOTS
        logger.function("num_features_for end: num_features=%d", num_features)
        return num_features
    if state_type in _CELL_STATE_TYPES:
        num_features = 2 * num_valid_cells + 1 + 2 * _NUM_NEIGHBOR_SLOTS
        logger.function("num_features_for end: num_features=%d", num_features)
        return num_features
    if state_type in _POLAR_REGIONAL_NEIGHBOR_STATE_TYPES:
        per_neighbor_width = 2 * num_own_regions + 1
        num_features = 4 * num_polar_bins + 1 + per_neighbor_width * _NUM_NEIGHBOR_SLOTS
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
