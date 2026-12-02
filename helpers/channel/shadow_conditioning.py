"""Shadow fading for virtual (radio-map) cells, from the real UEs' values (weighted average).

Shadowing in dB is Gaussian with sigma 4 dB (LOS) or 6 dB (NLOS), and spatially correlated
as exp(-d / D) with D = corrDistSF = 37 m (installed UMa_LoS.json; NLOS taken as the same).

For a cell with UE weights w_j = exp(-d_j / D):
  mean      = sum_j w_j s_j / (1 + sum_j w_j)     (shrinks to 0 with no UEs nearby)
  deviation = sigma_cell * sqrt(1 - r2),  r2 = S / (1 + S),  S = sum_j w_j
so a cell with no UE nearby gets a full-sigma random draw, and a cell next to UEs follows them.
"""

import numpy as np

SF_DECORR_DIST_M = 37.0   # corrDistSF
SIGMA_LOS_DB = 4.0        # sigmaSF, UMa LOS
SIGMA_NLOS_DB = 6.0       # sigmaSF, UMa NLOS


def sigma_db(los: np.ndarray) -> np.ndarray:
    return np.where(los, SIGMA_LOS_DB, SIGMA_NLOS_DB)


def kernel_weights(cell_xy: np.ndarray, ue_xy: np.ndarray) -> np.ndarray:
    """w[c, j] = exp(-d_cj / D) between cells [C, 2] and UEs [N, 2]. Depends on positions only."""
    dist = np.linalg.norm(cell_xy[:, None, :] - ue_xy[None, :, :], axis=-1)
    return np.exp(-dist / SF_DECORR_DIST_M)


def cell_shadowing(w: np.ndarray, ue_sf_db: np.ndarray, cell_sigma: np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    """Shadowing (dB) at cells for one BS: weighted mean of the UE values plus a random deviation."""
    S = w.sum(axis=1)
    mean = (w @ ue_sf_db) / (1.0 + S)
    r2 = S / (1.0 + S)
    dev = cell_sigma * np.sqrt(np.clip(1.0 - r2, 0.0, None))
    return mean + dev * rng.standard_normal(w.shape[0])
