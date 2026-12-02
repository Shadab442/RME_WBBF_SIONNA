"""Per-run environment table: LOS state and shadowing per BS on a 20 m grid.

Built once per run from Sionna's own UMa scenario, in one set_topology call over all
cells, so the shadowing correlation is Sionna's. Real UEs and radio-map cells both
read from this table, so they see the same environment. The table covers 1680 m.

From Sionna:
  - LOS probability: scenario.los_probability (TR 38.901 section 7.4.2).
  - Shadowing: drawn by Sionna in the same call, with its correlation and
    per-state standard deviations.

Our own parts:
  - LOS: one independent draw per (BS, cell) against Sionna's probability, fixed for
    the run. Indoor cells are never LOS (they take the O2I path). The draw is written
    back into the scenario, and the shadowing is redrawn with those LOS states, as
    helpers/channel_state.py does for held LOS.
"""

import numpy as np
import torch

AREA_HALF_M = 840.0   # covers the whole network (outer sectors reach about 790 m)
CELL_M = 20.0
NUM_CELLS_1D = int(round(2 * AREA_HALF_M / CELL_M))  # 84


def _cell_centers() -> np.ndarray:
    """[NUM_CELLS_1D**2, 2] centres of the 20 m grid, row-major (x fastest)."""
    edges = -AREA_HALF_M + CELL_M * (np.arange(NUM_CELLS_1D) + 0.5)
    gx, gy = np.meshgrid(edges, edges)
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def build_environment_table(channel_model, topology, ut_height_m: float, rng: np.random.Generator,
                            all_los: bool = False, all_los_indoor: bool = False) -> dict:
    """Build the per-run table: LOS, SF (dB) per BS and the indoor label per cell.

    One set_topology call per BS over all cells. Each BS link's shadowing depends only on
    that BS and the UE, so a single-BS call gives the same values as a joint call, at a
    fraction of the memory. LOS is redrawn per link and written back, and the shadowing is
    redrawn with it, as helpers/channel_state.py does for held LOS.
    """
    device, dtype = topology.bs_loc.device, topology.bs_loc.dtype
    centers = _cell_centers()
    n = centers.shape[0]
    indoor = topology.block_label(centers)  # [n] bool
    ut = torch.tensor(np.concatenate([centers, np.full((n, 1), ut_height_m)], axis=1),
                      dtype=dtype, device=device).unsqueeze(0)
    zeros = torch.zeros(1, n, 3, dtype=dtype, device=device)
    in_state = torch.tensor(indoor, dtype=torch.bool, device=device).unsqueeze(0)

    num_bs = topology.bs_loc.shape[1]
    p_los = np.zeros((num_bs, n))
    los = np.zeros((num_bs, n), dtype=bool)
    sf_db = np.zeros((num_bs, n))
    depth = np.zeros((num_bs, n))
    for b in range(num_bs):
        bs_loc = topology.bs_loc[:, b:b + 1].clone()  # copies: Sionna must not write into the topology
        bs_orient = topology.bs_orientations[:, b:b + 1].clone()
        channel_model.set_topology(ut, bs_loc, zeros, bs_orient, zeros, in_state, None, None)
        scenario = channel_model._scenario
        p = scenario.los_probability[0, 0].detach().cpu().numpy()  # [n]
        p_los[b] = p
        depth[b] = scenario.distance_2d_in[0, 0].detach().cpu().numpy()  # indoor depth, cached per cell
        # LOS: one independent draw per cell; indoor cells are never LOS.
        link_los = (rng.random(n) < p) & ~indoor
        if all_los:  # sensitivity test: every outdoor link is LOS
            link_los = ~indoor
        if all_los and all_los_indoor:  # sensitivity test: indoor links are LOS too (O2I still applies)
            link_los = np.ones(n, dtype=bool)
        los[b] = link_los
        los_t = torch.as_tensor(link_los, dtype=torch.bool, device=device).view(1, 1, n)
        scenario._update_attr("_los", los_t)
        scenario._compute_lsp_log_mean_std()
        scenario._compute_pathloss_basic()
        channel_model._lsp_sampler.topology_updated_callback()
        channel_model._lsp = channel_model._lsp_sampler()
        sf_linear = channel_model._lsp.sf[0, 0].detach().cpu().numpy()
        sf_db[b] = 10.0 * np.log10(sf_linear)
    return {"centers": centers, "indoor": indoor, "los": los, "sf_db": sf_db, "p_los": p_los, "depth_m": depth,
            "indoor_los_allowed": bool(all_los and all_los_indoor)}


def lookup_indoor(table: dict, xy: np.ndarray) -> np.ndarray:
    """Indoor label for positions xy [N, 2], nearest cell (the label is per block)."""
    ix = np.clip(np.floor((xy[:, 0] + AREA_HALF_M) / CELL_M).astype(int), 0, NUM_CELLS_1D - 1)
    iy = np.clip(np.floor((xy[:, 1] + AREA_HALF_M) / CELL_M).astype(int), 0, NUM_CELLS_1D - 1)
    return table["indoor"][iy * NUM_CELLS_1D + ix]


def lookup_depth(table: dict, bs: int, xy: np.ndarray) -> np.ndarray:
    """Nearest-cell indoor 2D depth (m) for positions xy [N, 2]."""
    ix = np.clip(np.floor((xy[:, 0] + AREA_HALF_M) / CELL_M).astype(int), 0, NUM_CELLS_1D - 1)
    iy = np.clip(np.floor((xy[:, 1] + AREA_HALF_M) / CELL_M).astype(int), 0, NUM_CELLS_1D - 1)
    return table["depth_m"][bs][iy * NUM_CELLS_1D + ix]


def lookup_los(table: dict, bs: int, xy: np.ndarray) -> np.ndarray:
    """Nearest-cell LOS state for positions xy [N, 2]. LOS is binary, so no interpolation."""
    ix = np.clip(np.floor((xy[:, 0] + AREA_HALF_M) / CELL_M).astype(int), 0, NUM_CELLS_1D - 1)
    iy = np.clip(np.floor((xy[:, 1] + AREA_HALF_M) / CELL_M).astype(int), 0, NUM_CELLS_1D - 1)
    return table["los"][bs][iy * NUM_CELLS_1D + ix]


def lookup_sf_db(table: dict, bs: int, xy: np.ndarray) -> np.ndarray:
    """Bilinear shadowing (dB) for positions xy [N, 2] from the cell-centre grid."""
    fx = (xy[:, 0] + AREA_HALF_M) / CELL_M - 0.5
    fy = (xy[:, 1] + AREA_HALF_M) / CELL_M - 0.5
    x0 = np.clip(np.floor(fx).astype(int), 0, NUM_CELLS_1D - 2)
    y0 = np.clip(np.floor(fy).astype(int), 0, NUM_CELLS_1D - 2)
    tx = np.clip(fx - x0, 0.0, 1.0)
    ty = np.clip(fy - y0, 0.0, 1.0)
    grid = table["sf_db"][bs].reshape(NUM_CELLS_1D, NUM_CELLS_1D)  # [iy, ix]
    v00 = grid[y0, x0]
    v10 = grid[y0, x0 + 1]
    v01 = grid[y0 + 1, x0]
    v11 = grid[y0 + 1, x0 + 1]
    return (1 - ty) * ((1 - tx) * v00 + tx * v10) + ty * ((1 - tx) * v01 + tx * v11)
