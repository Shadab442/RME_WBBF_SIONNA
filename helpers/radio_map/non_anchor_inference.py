"""Non-anchor region inference.

Step 3 of the non-anchor pipeline. Anchors keep their known region. Each non-anchor
UE is scored against the per-region statistics from regional_statistics.py:
  - bayesian_region_weights: soft posterior over near/mid/far (grid-cell kernel density),
  - mahalanobis_region_weights: hard nearest region (grid-cell mean and covariance),
"""

import numpy as np

from .regional_statistics import (fit_region_gmms, gmm_log_density, grid_region_moments,
                                  region_log_density, region_log_density_nd)


# Normalize per-region log densities into a posterior, with an optional prior over regions.
def _posterior_from_log_density(log_density: np.ndarray, prior: np.ndarray = None) -> np.ndarray:
    """Return [num_ue, num_regions] posterior rows that sum to 1.

    prior: [num_regions] prior probabilities (e.g. near, mid, far). None means uniform.
    A UE with no support in any populated region falls back to the prior over the populated regions.
    """
    log_density = log_density.copy()
    row_max = log_density.max(axis=1, keepdims=True)
    dead = ~np.isfinite(row_max[:, 0])
    log_density[dead] = np.where(np.isfinite(log_density[dead]), 0.0, -np.inf)
    if prior is not None:
        log_density = log_density + np.log(np.asarray(prior, dtype=float))[None, :]
    row_max = log_density.max(axis=1, keepdims=True)
    posterior = np.exp(log_density - row_max)
    return posterior / posterior.sum(axis=1, keepdims=True)


# Score non-anchors by a Bayesian posterior over regions.
def bayesian_region_weights(sector_idx: np.ndarray, rsrp_db: np.ndarray, sinr_db: np.ndarray,
                            location_reporting_mask: np.ndarray, region_idx_true: np.ndarray,
                            gt_rsrp_db: np.ndarray, gt_sinr_db: np.ndarray, gt_region_idx: np.ndarray,
                            num_regions: int, bandwidth_rsrp_db: float,
                            bandwidth_sinr_db: float = None, neighbor_ids: np.ndarray = None,
                            bs_rsrp_meas: np.ndarray = None, gt_bs_rsrp: np.ndarray = None,
                            num_neighbours: int = 2, bandwidth_neighbour_db: float = None,
                            prior: np.ndarray = None) -> np.ndarray:
    """Soft near/mid/far weight per UE from a per-sector ground-truth radio map.

    Anchors: indicator weight 1 on their known region. Non-anchors: posterior
    q[u, r] proportional to prior(r) * p(x_u | r), with a uniform prior and p(x | r)
    a 2-D Gaussian kernel density over the (RSRP, SINR) of the ground-truth virtual
    UEs of region r in the UE's sector. Each region's density is normalized by its
    cell count, so larger regions do not win by size alone.

    :param sector_idx: [num_ue] sector per UE; -1 excluded (weight row stays zero).
    :param rsrp_db, sinr_db: [num_ue] measured RSRP [dBm] and SINR [dB].
    :param location_reporting_mask: [num_ue] True for anchors.
    :param region_idx_true: [num_ue] known region of each UE (used for anchors); -1 excluded.
    :param gt_rsrp_db, gt_sinr_db: [num_bs, num_cells] ground-truth values at the current tilts.
    :param gt_region_idx: [num_bs, num_cells] region per virtual cell; -1 excluded.
    :param num_regions: region count.
    :param bandwidth_rsrp_db: KDE bandwidth H_RSRP [dB].
    :param bandwidth_sinr_db: KDE bandwidth H_SINR [dB]; defaults to bandwidth_rsrp_db.
    :param neighbor_ids: [num_bs, max_neighbors] neighbour list per sector, or None for the
        two-feature (RSRP, SINR) kernel. With it, each sector's kernel also uses the RSRP of its
        first num_neighbours neighbours.
    :param bs_rsrp_meas: [num_ue, num_bs] measured RSRP [dBm] from every transmitting BS.
    :param gt_bs_rsrp: [num_bs, num_bs, cells] map RSRP [dBm], indexed [sector, BS, cell].
    :param bandwidth_neighbour_db: KDE bandwidth for each neighbour RSRP; defaults to bandwidth_rsrp_db.
    :output: [num_ue, num_regions] weights. Each resolved UE's row sums to 1
        (zero for excluded UEs and anchors with no known region).
    """
    if bandwidth_sinr_db is None:
        bandwidth_sinr_db = bandwidth_rsrp_db
    if bandwidth_neighbour_db is None:
        bandwidth_neighbour_db = bandwidth_rsrp_db
    num_ue = sector_idx.shape[0]
    weights = np.zeros((num_ue, num_regions))

    # Anchors: indicator on their known region.
    anchor = location_reporting_mask & (sector_idx >= 0) & (region_idx_true >= 0)
    anchor_ids = np.where(anchor)[0]
    weights[anchor_ids, region_idx_true[anchor_ids]] = 1.0

    # Non-anchors: kernel posterior over regions, sector by sector.
    for s in range(gt_region_idx.shape[0]):
        non_anchor_ids = np.where((sector_idx == s) & ~location_reporting_mask)[0]
        if non_anchor_ids.size == 0:
            continue
        if neighbor_ids is None:
            log_density = region_log_density(rsrp_db[non_anchor_ids], sinr_db[non_anchor_ids], gt_rsrp_db,
                                             gt_sinr_db, gt_region_idx, s, num_regions,
                                             bandwidth_rsrp_db, bandwidth_sinr_db)
        else:
            nb = neighbor_ids[s]
            nb = nb[nb >= 0][:num_neighbours]
            x = np.concatenate([np.stack([rsrp_db[non_anchor_ids], sinr_db[non_anchor_ids]], axis=1),
                                bs_rsrp_meas[non_anchor_ids][:, nb]], axis=1)
            g = np.concatenate([np.stack([gt_rsrp_db[s], gt_sinr_db[s]], axis=1),
                                gt_bs_rsrp[s][nb].T], axis=1)
            bandwidths = np.array([bandwidth_rsrp_db, bandwidth_sinr_db] + [bandwidth_neighbour_db] * len(nb))
            log_density = region_log_density_nd(x, g, gt_region_idx[s], num_regions, bandwidths)

        weights[non_anchor_ids] = _posterior_from_log_density(log_density, prior)
    return weights


# Score non-anchors by a posterior from one Gaussian mixture per region.
def gmm_region_weights(sector_idx: np.ndarray, rsrp_db: np.ndarray, sinr_db: np.ndarray,
                       location_reporting_mask: np.ndarray, region_idx_true: np.ndarray,
                       gt_rsrp_db: np.ndarray, gt_sinr_db: np.ndarray, gt_region_idx: np.ndarray,
                       num_regions: int, n_components: int, seed: int = 0,
                       prior: np.ndarray = None) -> np.ndarray:
    """Soft weights per UE with each region's density given by a Gaussian mixture fitted to its
    grid cells. Anchors are indicators on their known region, as in bayesian_region_weights.
    """
    num_ue = sector_idx.shape[0]
    weights = np.zeros((num_ue, num_regions))
    anchor = location_reporting_mask & (sector_idx >= 0) & (region_idx_true >= 0)
    anchor_ids = np.where(anchor)[0]
    weights[anchor_ids, region_idx_true[anchor_ids]] = 1.0
    for s in range(gt_region_idx.shape[0]):
        non_anchor_ids = np.where((sector_idx == s) & ~location_reporting_mask)[0]
        if non_anchor_ids.size == 0:
            continue
        models = fit_region_gmms(gt_rsrp_db, gt_sinr_db, gt_region_idx, s, num_regions, n_components, seed)
        log_density = gmm_log_density(rsrp_db[non_anchor_ids], sinr_db[non_anchor_ids], models)
        weights[non_anchor_ids] = _posterior_from_log_density(log_density, prior)
    return weights


# Score non-anchors by nearest region in Mahalanobis distance.
def mahalanobis_region_weights(sector_idx, rsrp_db, sinr_db, location_reporting_mask, region_idx_true,
                               gt_rsrp_db, gt_sinr_db, gt_region_idx, num_regions):
    """Hard nearest-region assignment by Mahalanobis distance to each region's grid-cell statistics.

    Anchors: indicator on their known region. Non-anchors: each region's (RSRP, SINR) mean and
    full covariance come from the ground-truth grid cells of the UE's sector (radio map).
    The UE goes to the region with the smallest squared Mahalanobis distance.
    """
    num_ue = sector_idx.shape[0]
    weights = np.zeros((num_ue, num_regions))

    # Anchors: indicator on their known region.
    anchor = location_reporting_mask & (sector_idx >= 0) & (region_idx_true >= 0)
    ids = np.where(anchor)[0]
    weights[ids, region_idx_true[ids]] = 1.0

    # Non-anchors: nearest region by squared Mahalanobis distance, sector by sector.
    for s in range(gt_region_idx.shape[0]):
        non = np.where((sector_idx == s) & ~location_reporting_mask)[0]
        if non.size == 0:
            continue
        x = np.stack([rsrp_db[non], sinr_db[non]], axis=1)
        moments = grid_region_moments(gt_rsrp_db, gt_sinr_db, gt_region_idx, s, num_regions)
        d2 = np.full((non.size, num_regions), np.inf)
        for r, moment in enumerate(moments):
            if moment is None:
                continue
            mu, cov = moment
            diff = x - mu
            d2[:, r] = np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff)
        weights[non] = 0.0
        weights[non, d2.argmin(axis=1)] = 1.0
    return weights
