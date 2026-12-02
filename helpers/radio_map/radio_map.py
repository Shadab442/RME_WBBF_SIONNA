"""Ground-truth radio map over every sector's grid cells, evaluated at the live tilts.

Each grid cell is a virtual UE. Its large-scale state (pathloss, LOS, shadowing and indoor
depth) comes from the per-run environment table, the same table the real UEs read, so the
map and the UEs see the same environment. build_radio_map() builds that state once per run.
Only the tilt-dependent antenna gain changes between intervals, so evaluate() is one
power/KPI pass with no channel resampling.
"""

import numpy as np
import torch

from ..channel.channel_state import LargeScaleChannel, LargeScaleState
from ..channel.environment_table import lookup_depth, lookup_los, lookup_sf_db


class VirtualGridRadioMap:
    """Per-sector ground-truth RSRP/SINR of every grid cell at a given tilt vector.

    :ivar state: LargeScaleState over num_bs * cells_per_sector virtual UEs, sector-major
        (virtual UE k = sector * cells_per_sector + cell).
    """

    def __init__(self, kpi_manager, state: LargeScaleState, num_bs: int, cells_per_sector: int):
        self.kpi_manager = kpi_manager
        self.state = state
        self.num_bs = num_bs
        self.cells_per_sector = cells_per_sector
        self._cached_key = None
        self._rsrp_db = None
        self._sinr_db = None
        self._bs_rsrp_db = None

    def evaluate(self, tilt_deg) -> tuple:
        """Ground-truth (rsrp_db, sinr_db), each [num_bs, cells_per_sector], at tilt_deg [num_bs].

        Results are cached per tilt vector, so the pre- and post-decision measurements
        of one interval share a single evaluation when their tilts match.
        """
        tilt = np.asarray(tilt_deg, dtype=float)
        key = tuple(np.round(tilt, 6))
        if key != self._cached_key:
            power_w = self.kpi_manager.resolve_power_at_tilt(self.state, tilt)[0]
            kpis = self.kpi_manager.compute_ue_kpis(power_w[None, :, :])
            shape = (self.num_bs, self.cells_per_sector)
            self._rsrp_db = kpis["rsrp_dbm"][0].reshape(shape)
            self._sinr_db = kpis["sinr_db"][0].reshape(shape)
            # Per-BS RSRP [dBm] of every cell: [transmitting BS, sector, cell].
            with np.errstate(divide="ignore"):
                bs_rsrp = 10.0 * np.log10(power_w) + 30.0
            self._bs_rsrp_db = bs_rsrp.reshape(self.num_bs, self.num_bs, self.cells_per_sector)
            self._cached_key = key
        return self._rsrp_db, self._sinr_db

    def bs_rsrp(self, tilt_deg) -> np.ndarray:
        """Per-BS RSRP [dBm] for every cell, indexed [sector, transmitting BS, cell].

        Shares the cache with evaluate(), so no extra channel work is done.
        """
        self.evaluate(tilt_deg)
        return np.transpose(self._bs_rsrp_db, (1, 0, 2))


def build_radio_map(channel_model, topology, grid_points: np.ndarray, ut_height_m: float,
                    env_table: dict, kpi_manager, cell_los: np.ndarray = None,
                    cell_sf_db: np.ndarray = None, force_los=None,
                    disable_shadow_fading: bool = False) -> VirtualGridRadioMap:
    """Build the grid's ground-truth state from the environment table, one sector at a time.

    Each sector's grid cells are a virtual UE set with their block's indoor label. LOS, shadowing
    and indoor depth come from the same table as the real UEs, so the map and the UEs see the
    same environment. The state is fixed for the run.

    :param channel_model: a channel model instance used only for these calls.
    :param grid_points: [num_bs, cells, 2] grid cell centres per sector.
    :param env_table: the per-run table from helpers.channel.environment_table.
    :param force_los, disable_shadow_fading: the run's channel settings; the map follows them like the UEs do
        (forced LOS on every link; no shadow fading).
    """
    device, dtype = topology.bs_loc.device, topology.bs_loc.dtype
    num_bs = grid_points.shape[0]
    grid_channel = LargeScaleChannel(channel_model)
    parts = {"total_pathloss_db": [], "theta_lcs": [], "phi_lcs": []}
    n = grid_points.shape[1]
    for s in range(num_bs):
        xy = grid_points[s]
        n = xy.shape[0]
        virtual_loc = torch.tensor(np.concatenate([xy, np.full((n, 1), ut_height_m)], axis=1),
                                   dtype=dtype, device=device).unsqueeze(0)
        bs_virtual_loc = topology.mirror_bs_loc(virtual_loc)
        zeros_ut = torch.zeros(1, n, 3, dtype=dtype, device=device)
        indoor = topology.block_label(xy)
        in_state = torch.tensor(indoor, dtype=torch.bool, device=device).unsqueeze(0)
        channel_model.set_topology(virtual_loc, topology.bs_loc.clone(), zeros_ut,
                                   topology.bs_orientations.clone(), zeros_ut, in_state, None, bs_virtual_loc)
        if cell_los is None:
            los = np.stack([lookup_los(env_table, b, xy) for b in range(num_bs)]) & (~indoor[None, :] | env_table["indoor_los_allowed"])
            sf = np.stack([lookup_sf_db(env_table, b, xy) for b in range(num_bs)])
        else:
            los = cell_los[s] & (~indoor[None, :] | env_table["indoor_los_allowed"])
            sf = cell_sf_db[s]
        if force_los is not None:
            los = np.full(los.shape, bool(force_los))
        if disable_shadow_fading:
            sf = np.zeros(np.shape(sf))
        depth = np.stack([lookup_depth(env_table, b, xy) for b in range(num_bs)]) * indoor[None, :]
        cell_state = grid_channel.generate_state(
            torch.as_tensor(los, dtype=torch.bool, device=device).unsqueeze(0),
            torch.as_tensor(sf, dtype=dtype, device=device).unsqueeze(0),
            torch.as_tensor(depth, dtype=dtype, device=device).unsqueeze(0))
        for key in parts:
            parts[key].append(getattr(cell_state, key).detach().clone())
    state = LargeScaleState(**{key: torch.cat(values, dim=2) for key, values in parts.items()})
    return VirtualGridRadioMap(kpi_manager, state, num_bs, n)
