"""Per-region statistics from the radio map and from measured UEs.

Step 2 of the non-anchor pipeline. Turns map values (or real-UE values) into the
per-region quantities that step 3 scores against:
  - Gaussian kernel log-density of a UE's (RSRP, SINR) per region, from grid cells (Bayesian),
  - grid-cell mean and covariance per region (Mahalanobis),
  - Gaussian mixture per region fitted to the grid cells (GMM estimator).
"""

import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture


# Collect grid-cell values for one sector and region.
def grid_cells_in_region(gt_rsrp_db: np.ndarray, gt_sinr_db: np.ndarray, gt_region_idx: np.ndarray,
                         sector: int, region: int) -> np.ndarray:
    """Return [n, 2] (RSRP, SINR) of the sector's grid cells in one region."""
    in_region = gt_region_idx[sector] == region
    return np.stack([gt_rsrp_db[sector, in_region], gt_sinr_db[sector, in_region]], axis=1)


# Fit mean and full covariance per region from grid cells.
def grid_region_moments(gt_rsrp_db: np.ndarray, gt_sinr_db: np.ndarray, gt_region_idx: np.ndarray,
                        sector: int, num_regions: int) -> list:
    """Return [(mean [2], cov [2, 2]) or None] per region; None when a region has under 2 cells."""
    moments = []
    for r in range(num_regions):
        g = grid_cells_in_region(gt_rsrp_db, gt_sinr_db, gt_region_idx, sector, r)
        if g.shape[0] < 2:
            moments.append(None)
            continue
        mean = g.mean(axis=0)
        cov = np.cov(g, rowvar=False) + 1e-6 * np.eye(2)
        moments.append((mean, cov))
    return moments


# Gaussian kernel log-density of each UE per region, from one sector's grid cells.
def region_log_density_nd(x: np.ndarray, g: np.ndarray, cell_region: np.ndarray, num_regions: int,
                          bandwidths: np.ndarray) -> np.ndarray:
    """Return [num_ue, num_regions] log density, with -inf for a region with no grid cells.

    x: [num_ue, D] measured features; g: [num_cells, D] grid-cell features (same D, same order);
    cell_region: [num_cells] region per cell (-1 excluded); bandwidths: [D] kernel bandwidth per
    feature. The kernel is a diagonal Gaussian. Each region's log density is the log-sum-exp
    over its cells, minus log(cell count), so a larger region does not win by size alone.
    Constant factors cancel in the posterior.
    """
    valid = cell_region >= 0
    g, cell_region = g[valid], cell_region[valid]
    d = (x[:, None, :] - g[None, :, :]) / bandwidths
    log_kernel = -0.5 * np.sum(d ** 2, axis=2)  # [num_ue, num_cells]
    log_density = np.full((x.shape[0], num_regions), -np.inf)
    for r in range(num_regions):
        in_region = cell_region == r
        if not in_region.any():
            continue
        log_density[:, r] = logsumexp(log_kernel[:, in_region], axis=1) - np.log(in_region.sum())
    return log_density


def region_log_density(rsrp_db: np.ndarray, sinr_db: np.ndarray, gt_rsrp_db: np.ndarray,
                       gt_sinr_db: np.ndarray, gt_region_idx: np.ndarray, sector: int,
                       num_regions: int, bandwidth_rsrp_db: float, bandwidth_sinr_db: float) -> np.ndarray:
    """Two-feature (RSRP, SINR) version of region_log_density_nd for one sector."""
    x = np.stack([rsrp_db, sinr_db], axis=1)
    g = np.stack([gt_rsrp_db[sector], gt_sinr_db[sector]], axis=1)
    return region_log_density_nd(x, g, gt_region_idx[sector], num_regions,
                                 np.array([bandwidth_rsrp_db, bandwidth_sinr_db]))


# Fit one Gaussian mixture per region, from one sector's grid cells.
def fit_region_gmms(gt_rsrp_db: np.ndarray, gt_sinr_db: np.ndarray, gt_region_idx: np.ndarray,
                    sector: int, num_regions: int, n_components: int, seed: int = 0) -> list:
    """Return one fitted GaussianMixture per region (None when a region has too few cells to fit)."""
    models = []
    for r in range(num_regions):
        g = grid_cells_in_region(gt_rsrp_db, gt_sinr_db, gt_region_idx, sector, r)
        if g.shape[0] < 2 * n_components:
            models.append(None)
            continue
        # reg_covar floors each variance at 0.1 dB^2, so nearly collinear cells cannot make the
        # covariance singular. If a fit still fails, the region is left unfitted.
        gm = GaussianMixture(n_components=n_components, covariance_type="full",
                             reg_covar=0.1, random_state=seed)
        try:
            models.append(gm.fit(g))
        except (ValueError, np.linalg.LinAlgError):
            models.append(None)
    return models


# Mixture log density of each UE per region.
def gmm_log_density(rsrp_db: np.ndarray, sinr_db: np.ndarray, models: list) -> np.ndarray:
    """Return [num_ue, num_regions] log density under each region's mixture (-inf if unfitted)."""
    x = np.stack([rsrp_db, sinr_db], axis=1)
    log_density = np.full((x.shape[0], len(models)), -np.inf)
    for r, gm in enumerate(models):
        if gm is not None:
            log_density[:, r] = gm.score_samples(x)
    return log_density
