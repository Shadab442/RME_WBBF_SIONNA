# Hex-grid BS site and sector geometry built on Sionna HexGrid.
import math

import numpy as np

import torch

from sionna.phy import PI
from sionna.sys.topology import HexGrid
from helpers.utils import get_logger

logger = get_logger(__name__)

NUM_SECTORS_PER_SITE = 3  # same 120-degree, 3-sector-per-site convention used throughout


class CellularTopology:
    """BS site/sector placement

    :ivar grid: the underlying :class:`~sionna.sys.topology.HexGrid`.
    :ivar bs_loc: [batch_size, num_bs, 3]. BS/sector positions [m].
    :ivar bs_orientations: [batch_size, num_bs, 3]. BS orientations
        [radian]; index 0 is yaw (sector boresight).
    :ivar site_loc: [num_cells, 2]. BS site (x, y) positions [m].
    :ivar num_cells: number of BS sites.
    :ivar num_bs: total sectors (``num_cells * num_sectors_per_site``).
    :ivar isd: inter-site distance [m].
    :ivar sector_adjacency: [num_bs, num_bs] bool, symmetric -- see
        _compute_sector_adjacency.
    :ivar neighbor_ids: [num_bs, max_neighbors] int, -1-padded fixed
        per-sector neighbor ordering, for per-neighbor (not pooled)
        breakdowns.
    :ivar max_neighbors: widest neighbor count across all sectors.
    """

    def __init__(
        self,
        scenario_params,
        num_rings: int,
        num_sectors_per_site: int = NUM_SECTORS_PER_SITE,
        batch_size: int = 1,
        precision=None,
        device=None,
        num_sites: int = None,
        azimuth_offset_deg: float = 0.0,
    ):
        """Configure a three-sector hex-grid topology.

        :param scenario_params: isd, bs_height, and min_bs_ut_dist.
        :param num_rings: HexGrid ring count; at least one (seven sites).
        :param num_sectors_per_site: supported value is three.
        :param batch_size: batch dimension for BS positions and orientations.
        :param azimuth_offset_deg: uniform offset to sector boresight yaws [deg];
            geometry and adjacency use the offset orientations.
        :param num_sites: optional number of sites to retain from the generated grid;
            truncated deployments use real BS positions without wraparound.
        """
        # Require three sectors per site.
        assert num_sectors_per_site == 3, (
            "sector_yaws below hardcodes the standard 3-sector, 120-degree "
            "boresight convention (60/180/300 deg); a different "
            "num_sectors_per_site would need a different yaw formula."
        )

        # Read input parameters
        self.num_sectors_per_site = num_sectors_per_site
        self.batch_size = batch_size
        self.min_bs_ut_dist = scenario_params["min_bs_ut_dist"]
        isd = scenario_params["isd"]
        bs_height = scenario_params["bs_height"]

        # Create hexagonal cellular grid
        self.grid = HexGrid(
            isd=isd.item(),
            cell_height=bs_height.item(),
            num_rings=num_rings,
            precision=precision,
            device=device,
        )
        num_cells = self.grid.num_cells

        # num_sectors_per_site co-located sectors per site
        bs_loc = self.grid.cell_loc.repeat_interleave(num_sectors_per_site, dim=0)
        bs_loc = bs_loc.unsqueeze(0).expand(batch_size, -1, -1).clone()
        dtype = bs_loc.dtype

        # Apply a uniform offset to the standard 60, 180, and 300 degree boresights.
        sector_yaws = torch.tensor([PI / 3.0, PI, 5.0 * PI / 3.0], dtype=dtype, device=bs_loc.device)
        sector_yaws = sector_yaws + math.radians(azimuth_offset_deg)
        bs_yaw = sector_yaws.repeat(num_cells)  # [num_bs]
        bs_yaw = bs_yaw.unsqueeze(0).expand(batch_size, -1).unsqueeze(-1)  # [batch, num_bs, 1]

        # Zero mechanical pitch; all downtilt is applied electrically.
        num_bs = num_cells * num_sectors_per_site
        bs_pitch = torch.zeros(batch_size, num_bs, 1, dtype=dtype, device=bs_loc.device)
        bs_roll = torch.zeros(batch_size, num_bs, 1, dtype=dtype, device=bs_loc.device)

        self.bs_loc = bs_loc
        self.bs_orientations = torch.cat([bs_yaw, bs_pitch, bs_roll], dim=-1)  # [batch, num_bs, 3]
        self.site_loc = bs_loc[0, ::num_sectors_per_site, :2]  # [num_cells, 2]
        self.num_cells = num_cells
        self.num_bs = num_bs
        self.isd = float(isd.item())

        # Truncate to a smaller standalone deployment, if requested.
        if num_sites is not None:
            assert 1 <= num_sites <= num_cells, f"num_sites must be in [1, {num_cells}], got {num_sites}"
            num_bs = num_sites * num_sectors_per_site
            self.bs_loc = self.bs_loc[:, :num_bs, :]
            self.bs_orientations = self.bs_orientations[:, :num_bs, :]
            self.site_loc = self.site_loc[:num_sites]
            self.num_cells = num_sites
            self.num_bs = num_bs
            # Disable wraparound for truncated deployments by broadcasting real BS positions.
            def mirror_bs_loc_truncated(ut_loc):
                # Matches mirror_bs_loc's own [batch, num_bs, num_ut, 3] output shape.
                batch_size, num_ut, _ = ut_loc.shape
                return self.bs_loc[:, :, None, :].expand(batch_size, -1, num_ut, -1)
            self.mirror_bs_loc = mirror_bs_loc_truncated
            logger.info("CellularTopology: truncated to num_sites=%d (num_bs=%d); "
                       "mirror_bs_loc overridden to a no-op (nothing to wrap around to)", num_sites, num_bs)

        # Neighboring sector IDs
        bs_xy = self.bs_loc[0, :, :2].detach().cpu().numpy()
        boresight_rad = self.bs_orientations[0, :, 0].detach().cpu().numpy()
        self.sector_adjacency = self._compute_sector_adjacency(bs_xy, boresight_rad, self.isd)
        # Adjacency over all four rhombus sides: the outer sides above plus the two inner sides shared
        # with the other sectors of the same site. Every sector has at least two neighbors.
        same_site = np.linalg.norm(bs_xy[:, None, :] - bs_xy[None, :, :], axis=-1) < 1e-6
        self.sector_adjacency_all_sides = self.sector_adjacency | (same_site & ~np.eye(num_bs, dtype=bool))
        neighbor_lists = [np.where(row)[0] for row in self.sector_adjacency]
        self.max_neighbors = max((len(nl) for nl in neighbor_lists), default=0)
        self.neighbor_ids = np.full((num_bs, self.max_neighbors), -1, dtype=int)
        for i, nl in enumerate(neighbor_lists):
            self.neighbor_ids[i, :len(nl)] = nl

        logger.info("CellularTopology constructed: num_cells=%d num_bs=%d isd=%.1f max_neighbors=%d",
                   self.num_cells, self.num_bs, self.isd, self.max_neighbors)

    # ==========================================================================
    # Network layout and adjacency
    # ==========================================================================

    @staticmethod
    def _compute_sector_adjacency(bs_xy: np.ndarray, boresight_rad: np.ndarray, isd: float) -> np.ndarray:
        """Return symmetric cross-site sector adjacency with a False diagonal.

        Neighbors share an outer rhombus edge. Candidate site directions are
        boresight +/-30 degrees at distance ISD; the reverse test identifies the
        neighboring sector. Same-site sectors are excluded.
        """
        logger.function("_compute_sector_adjacency start: num_sectors=%d", bs_xy.shape[0])

        def wrap(a):
            return (a + np.pi) % (2 * np.pi) - np.pi

        num_sectors = bs_xy.shape[0]
        site_dist = np.linalg.norm(bs_xy[:, None, :] - bs_xy[None, :, :], axis=-1)
        same_site = site_dist < 1e-6

        adjacency = np.zeros((num_sectors, num_sectors), dtype=bool)
        for i in range(num_sectors):
            for edge_dir in (boresight_rad[i] - np.pi / 6, boresight_rad[i] + np.pi / 6):
                target = bs_xy[i] + isd * np.array([np.cos(edge_dir), np.sin(edge_dir)])
                candidates = np.where((np.linalg.norm(bs_xy - target[None, :], axis=1) < isd * 0.05)
                                      & ~same_site[i])[0]
                if candidates.size == 0:
                    continue
                reverse_dir = wrap(edge_dir + np.pi)
                for j in candidates:
                    for j_edge_dir in (boresight_rad[j] - np.pi / 6, boresight_rad[j] + np.pi / 6):
                        if abs(wrap(j_edge_dir - reverse_dir)) < np.radians(5):
                            adjacency[i, j] = True
        np.fill_diagonal(adjacency, False)

        neighbor_counts = adjacency.sum(axis=1)
        logger.debug("_compute_sector_adjacency: neighbor count min=%d max=%d mean=%.1f",
                    int(neighbor_counts.min()), int(neighbor_counts.max()), float(neighbor_counts.mean()))
        if (neighbor_counts == 0).any():
            logger.warning("_compute_sector_adjacency: %d sector(s) with ZERO neighbors",
                          int((neighbor_counts == 0).sum()))
        logger.function("_compute_sector_adjacency end")
        return adjacency

    @property
    def default_drop_radius(self) -> float:
        """Smallest disk radius that fully covers the hex-grid footprint
        (farthest site center + one hex radius)."""
        max_site_dist = torch.linalg.norm(self.site_loc, dim=-1).max()
        return float(max_site_dist.item() + self.grid.cell_radius.item())

    def is_within_coverage(self, xy: torch.Tensor) -> torch.Tensor:
        """True for points that lie within their nearest site's actual
        hexagon -- not just within the `default_drop_radius` disk,

        :param xy: [N, 2] candidate (x, y) positions [m].
        :output: [N] bool tensor.
        """
        logger.function("is_within_coverage start: xy shape=%s", tuple(xy.shape))
        site_loc = self.site_loc.to(dtype=xy.dtype, device=xy.device)
        cell_radius = self.grid.cell_radius.to(dtype=xy.dtype, device=xy.device)

        dist_to_sites = torch.linalg.norm(xy[:, None, :] - site_loc[None, :, :], dim=-1)
        nearest_dist, nearest_idx = dist_to_sites.min(dim=-1)

        # Hex boundary radius varies with angle:
        # largest at vertices, smallest at edge midpoints.
        delta = xy - site_loc[nearest_idx]
        angle = torch.atan2(delta[:, 1], delta[:, 0])
        offset = torch.remainder(angle, math.pi / 3.0) - math.pi / 6.0
        hex_boundary = cell_radius * math.cos(math.pi / 6.0) / torch.cos(offset)
        within = nearest_dist <= hex_boundary
        logger.debug("is_within_coverage: %d/%d points inside", int(within.sum()), within.numel())
        logger.function("is_within_coverage end")
        return within

    def mirror_bs_loc(self, ut_loc: torch.Tensor) -> torch.Tensor:
        """Wraparound topology: 
        use the nearest mirror of each BS site for every UE to avoid edge effects.

        :param ut_loc: [batch_size, num_ut, 3].
        :output bs_virtual_loc: [batch_size, num_bs, num_ut, 3]. Feeds
            directly into `channel_model.set_topology`'s
            ``bs_virtual_loc`` argument.
        """
        logger.function("mirror_bs_loc start: ut_loc shape=%s", tuple(ut_loc.shape))
        batch_size, num_ut, _ = ut_loc.shape
        # [num_cells, 7, 3]: each site's own position + its 6 mirror images.
        mirror_cell_loc = self.grid.mirror_cell_loc.to(dtype=ut_loc.dtype, device=ut_loc.device)

        # [batch, num_ut, num_cells, 7]
        dist = torch.norm(
            ut_loc[:, :, None, None, :] - mirror_cell_loc[None, None, :, :, :], dim=-1
        )
        closest_idx = dist.argmin(dim=-1, keepdim=True).unsqueeze(-1).expand(-1, -1, -1, -1, 3)
        mirror_expand = mirror_cell_loc[None, None].expand(batch_size, num_ut, -1, -1, -1)
        # [batch, num_ut, num_cells, 3]
        virtual_loc = torch.gather(mirror_expand, dim=3, index=closest_idx).squeeze(3)

        # Co-located sectors at a site share the same virtual site position.
        virtual_loc = virtual_loc.repeat_interleave(self.num_sectors_per_site, dim=2)
        result = virtual_loc.permute(0, 2, 1, 3)  # [batch, num_bs, num_ut, 3]
        logger.debug("mirror_bs_loc: result shape=%s", tuple(result.shape))
        logger.function("mirror_bs_loc end")
        return result

    # ==========================================================================
    # Sector rhombus grid
    # ==========================================================================

    def build_sector_rhombus_grid(self, cell_size: float) -> tuple:
        """Build per-sector rhombus grids and cache their oblique basis vectors.

        Cells use row-major (alpha, beta) ordering, symmetric about boresight.

        :param cell_size: target side length [m]; n = ceil(hex radius / cell_size).
        :output: (grid_points [num_bs, n*n, 2], n), with world-coordinate cell centers.
        """
        logger.function("build_sector_rhombus_grid start: cell_size=%.2f", cell_size)
        bs_xy = self.bs_loc[0, :, :2].detach().cpu().numpy()
        boresight_rad = self.bs_orientations[0, :, 0].detach().cpu().numpy()
        side_length = float(self.grid.cell_radius.item())

        # Grid resolution
        n = int(np.ceil(side_length / cell_size))

        # Two rhombus oblique basis vectors in +-60deg directions
        e1 = side_length * np.stack(
            [np.cos(boresight_rad - np.pi / 3), np.sin(boresight_rad - np.pi / 3)], axis=-1)
        e2 = side_length * np.stack(
            [np.cos(boresight_rad + np.pi / 3), np.sin(boresight_rad + np.pi / 3)], axis=-1)

        # Grid center coordinates
        frac = (np.arange(n) + 0.5) / n
        alpha, beta = np.meshgrid(frac, frac, indexing="ij")
        alpha, beta = alpha.reshape(-1), beta.reshape(-1)  # [n*n], row-major (a, b)
        grid_points = (bs_xy[:, None, :] + alpha[None, :, None] * e1[:, None, :]
                      + beta[None, :, None] * e2[:, None, :])  # [num_bs, n*n, 2]

        self._sector_grid_bs_xy = bs_xy
        self._sector_grid_e1 = e1
        self._sector_grid_e2 = e2
        self._sector_grid_n = n
        logger.info("build_sector_rhombus_grid: n=%d (%d cells/sector), grid_points shape=%s",
                   n, n * n, grid_points.shape)
        logger.function("build_sector_rhombus_grid end")
        return grid_points, n

    def assign_to_sector_rhombus_grid(self, ut_xy: np.ndarray) -> tuple:
        """Assign positions to geographic sector rhombi and fine-grid cells.

        Requires build_sector_rhombus_grid() first; assignment is independent of
        radio attachment.

        :param ut_xy: [num_ut, 2] positions [m].
        :output: (sector_idx, cell_idx), each [num_ut]; -1 outside all rhombi.
        """
        logger.function("assign_to_sector_rhombus_grid start: ut_xy shape=%s", ut_xy.shape)
        bs_xy, e1, e2, n = self._sector_grid_bs_xy, self._sector_grid_e1, self._sector_grid_e2, self._sector_grid_n

        # Initialization
        num_ut = ut_xy.shape[0]
        num_sectors = bs_xy.shape[0]
        sector_idx = np.full(num_ut, -1, dtype=int)
        cell_idx = np.full(num_ut, -1, dtype=int)
        unresolved = np.ones(num_ut, dtype=bool)

        # Check in each sector
        for s in range(num_sectors):
            # Check for the unresolved UEs
            if not unresolved.any():
                break
            idx_unresolved = np.where(unresolved)[0]

            # Check if the UE is inside this sector
            alpha, beta = self.sector_alpha_beta(s, ut_xy[idx_unresolved])

            inside = (alpha >= 0) & (alpha < 1) & (beta >= 0) & (beta < 1)
            matched = idx_unresolved[inside]

            # Convert fractional coordinates into grid indices
            a_idx = np.clip((alpha[inside] * n).astype(int), 0, n - 1)
            b_idx = np.clip((beta[inside] * n).astype(int), 0, n - 1)

            # Update matched sector and grid cell index
            sector_idx[matched] = s
            cell_idx[matched] = a_idx * n + b_idx

            # Update unresolved UEs
            unresolved[matched] = False

        logger.debug("assign_to_sector_rhombus_grid: resolved=%d/%d", int((sector_idx >= 0).sum()), num_ut)
        logger.function("assign_to_sector_rhombus_grid end")
        return sector_idx, cell_idx

    def sector_basis(self, sector_idx: int) -> tuple:
        """(bs_xy, e1, e2) for one sector -- thin accessor over the cache
        build_sector_rhombus_grid populates (must be called first)."""
        return (self._sector_grid_bs_xy[sector_idx],
               self._sector_grid_e1[sector_idx], self._sector_grid_e2[sector_idx])

    def sector_alpha_beta(self, sector_idx: int, xy: np.ndarray) -> tuple:
        """Project xy [N, 2] into the sector rhombus basis without clipping coordinates."""
        bs_xy, e1, e2 = self.sector_basis(sector_idx)
        d = xy - bs_xy
        cross = e1[0] * e2[1] - e1[1] * e2[0]
        alpha = (d[:, 0] * e2[1] - d[:, 1] * e2[0]) / cross
        beta = (e1[0] * d[:, 1] - e1[1] * d[:, 0]) / cross
        return alpha, beta

    # ==========================================================================
    # Hotspot regions (near / mid / far)
    # ==========================================================================

    def set_hotspot_region_lut(self, near_mask: np.ndarray, mid_mask: np.ndarray,
                               far_mask: np.ndarray) -> None:
        """Install calibrated near/mid/far masks before querying region membership.

        :param near_mask, mid_mask, far_mask: mutually exclusive [n, n] bool arrays,
            where n comes from build_sector_rhombus_grid(); cells in none of the
            three (e.g. within min_bs_ut_dist of the site) belong to no region.
        """
        n = self._sector_grid_n
        assert near_mask.shape == (n, n) and mid_mask.shape == (n, n) and far_mask.shape == (n, n), \
            f"hotspot region LUT shape must be ({n},{n}) to match the current grid resolution"
        assert not (near_mask & mid_mask).any(), "near_mask/mid_mask must be mutually exclusive"
        assert not (near_mask & far_mask).any(), "near_mask/far_mask must be mutually exclusive"
        assert not (mid_mask & far_mask).any(), "mid_mask/far_mask must be mutually exclusive"
        self._hotspot_region_lut_near = near_mask
        self._hotspot_region_lut_mid = mid_mask
        self._hotspot_region_lut_far = far_mask

    def hotspot_region_membership(self, sector_idx: int, xy: np.ndarray) -> dict:
        """Classify xy [N, 2] using the sector rhombus and calibrated region lookup.

        Requires build_sector_rhombus_grid() and set_hotspot_region_lut(). Points
        outside the rhombus or within min_bs_ut_dist are excluded. Each remaining
        point belongs to exactly one of near, mid, or far.

        :output: dict of [N] arrays: alpha, beta, eta, inside, near, mid, far,
            and near_mid (the union of near and mid).
        """
        bs_xy, _, _ = self.sector_basis(sector_idx)
        alpha, beta = self.sector_alpha_beta(sector_idx, xy)
        dist_to_site = np.linalg.norm(xy - bs_xy[None, :], axis=-1)
        inside = ((alpha >= 0) & (alpha < 1) & (beta >= 0) & (beta < 1)
                 & (dist_to_site >= float(self.min_bs_ut_dist)))
        eta = np.maximum(alpha, beta)
        n = self._sector_grid_n
        assert hasattr(self, "_hotspot_region_lut_near"), \
            "hotspot_region_membership needs set_hotspot_region_lut() called first (see SimulationEngine.__init__)"
        i_idx = np.clip(np.floor(alpha * n).astype(int), 0, n - 1)
        j_idx = np.clip(np.floor(beta * n).astype(int), 0, n - 1)
        near = inside & self._hotspot_region_lut_near[i_idx, j_idx]
        mid = inside & self._hotspot_region_lut_mid[i_idx, j_idx]
        far = inside & self._hotspot_region_lut_far[i_idx, j_idx]
        # Combined region for callers using a near_mid/far partition.
        near_mid = near | mid
        return dict(alpha=alpha, beta=beta, eta=eta, inside=inside, near=near, mid=mid, far=far,
                    near_mid=near_mid)

    # ==========================================================================
    # Indoor/outdoor blocks
    # ==========================================================================

    def build_indoor_outdoor_lut(self, rng: np.random.Generator, grid_points: np.ndarray, ring_cuts: tuple,
                                 angle_slices: tuple, outdoor_quota: tuple) -> np.ndarray:
        """Sector-aligned indoor/outdoor blocks, entirely indoor or entirely outdoor.

        Each sector is cut into three radial bands (near, mid, far, from ring_cuts) and each band
        into equal-angle slices over the sector's 120 degrees; one band x slice is one block.
        Every sector gets exactly outdoor_quota[band] randomly chosen outdoor blocks per band, so
        every band always has both indoor and outdoor blocks. Blocks tile the whole network (no
        extent constant); the zone closer than min_dist has no UEs and is labelled indoor.

        :param ring_cuts: (min_dist, near_cut, far_cut) [m] band radii.
        :param angle_slices: slices per band (near, mid, far).
        :param outdoor_quota: outdoor blocks per sector in each band; must be below the slice count.
        :param grid_points: [num_bs, n*n, 2] cell centres from build_sector_rhombus_grid().
        :output: indoor_mask [num_bs, n, n] bool, n from build_sector_rhombus_grid().
        """
        min_d, near_c, far_c = (float(v) for v in ring_cuts)
        assert 0.0 < min_d < near_c < far_c, f"ring_cuts must satisfy 0 < min < near < far, got {ring_cuts}"
        assert len(angle_slices) == 3 and len(outdoor_quota) == 3, "angle_slices and outdoor_quota need 3 entries (near, mid, far)"
        for name, n_sl, q in zip(("near", "mid", "far"), angle_slices, outdoor_quota):
            assert n_sl >= 2 and 0 <= q < n_sl, f"{name}: outdoor_quota {q} must be in [0, angle_slices={n_sl})"
        self._block_cuts = (min_d, near_c, far_c)
        self._block_slices = tuple(int(v) for v in angle_slices)
        self._block_indoor = np.ones((self.num_bs, 3, max(self._block_slices)), dtype=bool)
        for s_idx in range(self.num_bs):
            for band, (n_sl, q) in enumerate(zip(self._block_slices, outdoor_quota)):
                if q > 0:
                    self._block_indoor[s_idx, band, rng.choice(n_sl, size=int(q), replace=False)] = False
        n = self._sector_grid_n
        indoor_mask = self.block_label(grid_points.reshape(-1, 2)).reshape(self.num_bs, n, n)
        logger.info("build_indoor_outdoor_lut: sector blocks, slices=%s quota=%s cuts=%s; "
                   "realized indoor fraction of grid cells=%.3f",
                   self._block_slices, tuple(outdoor_quota), self._block_cuts, float(indoor_mask.mean()))
        return indoor_mask

    def _block_coords(self, xy: np.ndarray) -> tuple:
        """(sector, band, slice) of the block containing each point xy [N, 2].

        A point belongs to its nearest site's hexagon; the sector is the 120 degree wedge around
        that site's boresights; band -1 marks the zone closer than min_dist. Points outside the
        network take the nearest site's blocks.
        """
        assert hasattr(self, "_block_cuts"), "block lookups need build_indoor_outdoor_lut() first"
        xy = np.asarray(xy, dtype=float)
        site_xy = self.site_loc.detach().cpu().numpy()
        site = np.linalg.norm(xy[:, None, :] - site_xy[None, :, :], axis=-1).argmin(axis=1)
        d = xy - site_xy[site]
        r = np.linalg.norm(d, axis=1)
        yaws = self.bs_orientations[0, :, 0].detach().cpu().numpy().reshape(-1, self.num_sectors_per_site)[site]
        rel = (np.arctan2(d[:, 1], d[:, 0])[:, None] - yaws + np.pi) % (2 * np.pi) - np.pi
        k = np.abs(rel).argmin(axis=1)
        phi = rel[np.arange(len(xy)), k]
        sector = site * self.num_sectors_per_site + k
        min_d, near_c, far_c = self._block_cuts
        band = np.where(r < min_d, -1, np.where(r < near_c, 0, np.where(r < far_c, 1, 2)))
        n_band = np.array(self._block_slices)[np.clip(band, 0, 2)]
        sl = np.clip(np.floor((phi + np.pi / 3) / (2 * np.pi / 3) * n_band).astype(int), 0, n_band - 1)
        return sector, band, sl

    def block_label(self, xy: np.ndarray) -> np.ndarray:
        """Indoor (True) / outdoor (False) label of the block containing each point xy [N, 2]."""
        sector, band, sl = self._block_coords(xy)
        return np.where(band < 0, True, self._block_indoor[sector, np.clip(band, 0, 2), sl])

    def block_ids(self, xy: np.ndarray) -> np.ndarray:
        """Integer block id [N] for xy [N, 2]; equal ids mean the same block."""
        sector, band, sl = self._block_coords(xy)
        return np.where(band < 0, -(sector + 1), (sector * 3 + band) * max(self._block_slices) + sl)
