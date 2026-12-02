"""UE-placement strategies, built on top of a CellularTopology.
"""

import math

import numpy as np
import torch

from helpers.utils import get_logger

logger = get_logger(__name__)


class UeDropper:
    """Store shared topology, device, and sampling context for UE placement.

    :ivar topology: CellularTopology used for placement constraints.
    """

    def __init__(self, topology, dtype=None, device=None, generator=None):
        self.topology = topology
        self.dtype = dtype if dtype is not None else topology.bs_loc.dtype
        self.device = device if device is not None else topology.bs_loc.device
        self.generator = generator

    def disk_offset(self, radius: float, num_points: int, angle_center: float = None,
                    angle_half_width: float = None) -> torch.Tensor:
        """Sample area-uniform offsets within a disk or angular wedge.

        Use r = radius*sqrt(U). If supplied, angle_center and angle_half_width
        restrict the angle to center +/- half-width [rad].
        """

        logger.function("disk_offset start: radius=%.2f num_points=%d", radius, num_points)

        # Use sqrt(U) for uniform area density.
        r = radius * torch.sqrt(torch.rand(num_points, dtype=self.dtype, device=self.device, generator=self.generator))

        # Draw angle independently of radius to avoid correlated placement.
        u = torch.rand(num_points, dtype=self.dtype, device=self.device, generator=self.generator)
        if angle_center is None:  # over the entire circle
            theta = 2.0 * math.pi * u
        else:  # Within the angular wedge
            theta = angle_center + angle_half_width * (2.0 * u - 1.0)
        logger.debug("disk_offset: wedge_restricted=%s", angle_center is not None)

        offsets = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=-1)
        logger.function("disk_offset end: shape=%s", tuple(offsets.shape))
        return offsets

    def ellipse_offset(self, radial_radius: float, tangential_radius: float, num_points: int,
                       radial_dir: torch.Tensor) -> torch.Tensor:
        """Sample area-uniform offsets in individually oriented ellipses.

        :param radial_dir: [num_points, 2] unit radial vectors.
        :param radial_radius: semi-axis along radial_dir [m].
        :param tangential_radius: perpendicular semi-axis [m].
        """
        logger.function("ellipse_offset start: radial_radius=%.2f tangential_radius=%.2f num_points=%d",
                        radial_radius, tangential_radius, num_points)
        r = torch.sqrt(torch.rand(num_points, dtype=self.dtype, device=self.device, generator=self.generator))
        theta = 2.0 * math.pi * torch.rand(num_points, dtype=self.dtype, device=self.device, generator=self.generator)
        radial_component = radial_radius * r * torch.cos(theta)
        tangential_component = tangential_radius * r * torch.sin(theta)
        tangential_dir = torch.stack([-radial_dir[:, 1], radial_dir[:, 0]], dim=-1)
        offsets = radial_component[:, None] * radial_dir + tangential_component[:, None] * tangential_dir
        logger.function("ellipse_offset end: shape=%s", tuple(offsets.shape))
        return offsets

    def _same_block(self, xy_a: torch.Tensor, xy_b: torch.Tensor) -> torch.Tensor:
        """[N] bool: each point of xy_a lies in the same sector block as the matching point of xy_b."""
        ids_a = self.topology.block_ids(xy_a.detach().cpu().numpy())
        ids_b = self.topology.block_ids(xy_b.detach().cpu().numpy())
        return torch.as_tensor(ids_a == ids_b, dtype=torch.bool, device=self.device)

    def valid_points(self, centers: torch.Tensor, radius: float, max_rounds: int = 100,
                     min_dist_from_site: float = None, angle_center: float = None,
                     angle_half_width: float = None, radial_dir: torch.Tensor = None,
                     tangential_radius: float = None, keep_in_block: bool = False) -> torch.Tensor:
        """Sample offsets around centers [N, 2] subject to coverage and site clearance.

        :param radial_dir: optional [N, 2] unit vectors; selects elliptical sampling
            with radius as radial semi-axis and tangential_radius as the other.
            Otherwise use disk sampling with optional angular limits.
        :param keep_in_block: require each point to lie in the same sector block as its center.
        """
        logger.function("valid_points start: num_points=%d radius=%.2f", centers.shape[0], radius)

        # Initialization
        xy = centers.clone()
        valid = torch.zeros(centers.shape[0], dtype=torch.bool, device=self.device)
        if min_dist_from_site is not None:
            site_loc = self.topology.site_loc.to(dtype=self.dtype, device=self.device)

        # Fill up with valid points
        round_idx = 0
        for round_idx in range(max_rounds):
            # Check for pending valid points
            if valid.all():
                break
            pending = (~valid).nonzero(as_tuple=True)[0]

            # Generate pending valid points
            if radial_dir is not None:
                offsets = self.ellipse_offset(radius, tangential_radius, pending.shape[0], radial_dir[pending])
            else:
                offsets = self.disk_offset(radius, pending.shape[0], angle_center=angle_center,
                                           angle_half_width=angle_half_width)
            candidates = centers[pending] + offsets

            # Reject points outside network coverage footprint
            ok = self.topology.is_within_coverage(candidates)

            # Enforce min BS-UE distance
            if min_dist_from_site is not None:
                nearest_dist = torch.linalg.norm(
                    candidates[:, None, :] - site_loc[None, :, :], dim=-1
                ).min(dim=-1).values
                ok = ok & (nearest_dist >= min_dist_from_site)

            # Keep members in their center's building block (indoor/outdoor cannot mix)
            if keep_in_block:
                ok = ok & self._same_block(candidates, centers[pending])

            # Update the valid points
            xy[pending[ok]] = candidates[ok]
            valid[pending[ok]] = True

        logger.debug("valid_points: rounds_used=%d valid=%d/%d", round_idx + 1, int(valid.sum()), valid.numel())
        if not valid.all():
            logger.warning("valid_points: %d/%d points still invalid after max_rounds=%d",
                          int((~valid).sum()), valid.numel(), max_rounds)
        logger.function("valid_points end")
        return xy

    def walk_points(self, current_xy: torch.Tensor, ref_centers: torch.Tensor, deviation_radius: float,
                    step_radius: float, max_rounds: int = 100, min_dist_from_site: float = None,
                    radial_dir: torch.Tensor = None, tangential_radius: float = None,
                    keep_in_block: bool = False) -> torch.Tensor:
        """Take one bounded random-walk step per point using rejection sampling.

        Candidates must stay within the reference disk/ellipse, network footprint,
        and site-clearance limits. After max_rounds, unresolved points retain their
        previous positions.

        :param radial_dir: optional [N, 2] unit vectors for elliptical containment;
            deviation_radius and tangential_radius define its semi-axes. The step
            itself remains an isotropic disk sample.
        """
        logger.function("walk_points start: num_points=%d step_radius=%.2f", current_xy.shape[0], step_radius)

        # Initialization
        xy = current_xy.clone()
        valid = torch.zeros(current_xy.shape[0], dtype=torch.bool, device=self.device)
        if min_dist_from_site is not None:
            site_loc = self.topology.site_loc.to(dtype=self.dtype, device=self.device)

        # Fill up with valid steps
        round_idx = 0
        for round_idx in range(max_rounds):
            if valid.all():
                break
            pending = (~valid).nonzero(as_tuple=True)[0]

            # Retry from the original position so rejected steps do not accumulate drift.
            offsets = self.disk_offset(step_radius, pending.shape[0])
            candidates = current_xy[pending] + offsets

            # Enforce the cluster disk or ellipse boundary.
            if radial_dir is not None:
                delta = candidates - ref_centers[pending]
                rdir = radial_dir[pending]
                tdir = torch.stack([-rdir[:, 1], rdir[:, 0]], dim=-1)
                radial_comp = (delta * rdir).sum(-1)
                tangential_comp = (delta * tdir).sum(-1)
                ok = (radial_comp / deviation_radius) ** 2 + (tangential_comp / tangential_radius) ** 2 <= 1.0
            else:
                ok = torch.linalg.norm(candidates - ref_centers[pending], dim=-1) <= deviation_radius

            # Reject points outside network coverage footprint
            ok = ok & self.topology.is_within_coverage(candidates)

            # Enforce min BS-UE distance
            if min_dist_from_site is not None:
                nearest_dist = torch.linalg.norm(
                    candidates[:, None, :] - site_loc[None, :, :], dim=-1
                ).min(dim=-1).values
                ok = ok & (nearest_dist >= min_dist_from_site)

            # Members never leave their building block (indoor/outdoor cannot mix)
            if keep_in_block:
                ok = ok & self._same_block(candidates, current_xy[pending])

            # Update the valid points
            xy[pending[ok]] = candidates[ok]
            valid[pending[ok]] = True

        logger.debug("walk_points: rounds_used=%d valid=%d/%d", round_idx + 1, int(valid.sum()), valid.numel())
        if not valid.all():
            logger.debug("walk_points: %d/%d points kept their previous position after max_rounds=%d",
                         int((~valid).sum()), valid.numel(), max_rounds)
        logger.function("walk_points end")
        return xy

    def uniform(self, num_ut: int, ut_height: float, disk_radius: float = None,
               batch_size: int = None) -> torch.Tensor:
        """Sample UEs uniformly over the hex-grid footprint at a fixed height.

        Reject candidates outside coverage or within min_bs_ut_dist of any site.

        :param disk_radius: candidate disk radius; defaults to topology.default_drop_radius.
        :param batch_size: optional number of independent drops.
        :output: [num_ut, 3] positions, or [batch_size, num_ut, 3] when batched.
        """
        if batch_size is not None:
            return torch.stack([self.uniform(num_ut, ut_height, disk_radius) for _ in range(batch_size)], dim=0)

        logger.function("uniform start: num_ut=%d", num_ut)
        if disk_radius is None:
            disk_radius = self.topology.default_drop_radius

        site_loc = self.topology.site_loc.to(dtype=self.dtype, device=self.device)
        min_bs_ut_dist = self.topology.min_bs_ut_dist

        accepted = []
        n_accepted = 0
        max_rounds = 200
        round_idx = 0
        for round_idx in range(max_rounds):
            if n_accepted >= num_ut:
                break
            n_try = int((num_ut - n_accepted) * 1.5) + 8

            # Candidate generation
            r = disk_radius * torch.sqrt(torch.rand(n_try, dtype=self.dtype, device=self.device, generator=self.generator))
            theta = 2.0 * math.pi * torch.rand(n_try, dtype=self.dtype, device=self.device, generator=self.generator)
            candidates = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=-1)  # [n_try, 2]

            # UE rejection condition
            nearest_dist = torch.linalg.norm(
                candidates[:, None, :] - site_loc[None, :, :], dim=-1
            ).min(dim=-1).values
            far_enough = nearest_dist >= min_bs_ut_dist
            within_coverage = self.topology.is_within_coverage(candidates)

            kept = candidates[far_enough & within_coverage]
            accepted.append(kept)
            n_accepted += kept.shape[0]
        logger.debug("uniform: rounds_used=%d n_accepted=%d/%d", round_idx + 1, n_accepted, num_ut)
        if round_idx + 1 >= 0.75 * max_rounds and n_accepted >= num_ut:
            logger.warning("uniform: took %d/%d rejection rounds to fill %d UEs -- disk_radius/min_bs_ut_dist "
                          "margin is getting tight", round_idx + 1, max_rounds, num_ut)

        # Repeat until enough UEs
        ut_loc_xy = torch.cat(accepted, dim=0)
        if ut_loc_xy.shape[0] < num_ut:
            logger.warning("uniform: only %d/%d valid UE positions after %d rejection rounds",
                          ut_loc_xy.shape[0], num_ut, max_rounds)
            raise RuntimeError(
                f"Could not sample {num_ut} valid UE positions after {max_rounds} "
                "rejection rounds -- disk_radius may be too small relative to "
                "min_bs_ut_dist."
            )
        ut_loc_xy = ut_loc_xy[:num_ut]
        z = torch.full((num_ut, 1), float(ut_height), dtype=self.dtype, device=self.device)
        result = torch.cat([ut_loc_xy, z], dim=-1)  # [num_ut, 3]
        logger.function("uniform end: result shape=%s", tuple(result.shape))
        return result

    def hotspot_region_points(self, sector_idx: int, region_type: str, num_points: int,
                              deviation_radius: float, min_dist_from_site: float = None,
                              max_rounds: int = 300, tangential_radius: float = None,
                              want_indoor: bool = None, *, near_far_cutoffs: tuple) -> torch.Tensor:
        """Sample fresh reference points in one sector's selected hotspot region.

        Uniform oblique coordinates give uniform area density in the rhombus.
        The first half of max_rounds checks sampled boundary points on the cluster
        ellipse for region clearance. The second half relaxes that check. Raise
        RuntimeError if the requested count still cannot be placed.

        :param region_type: "near", "mid", "far", or "near_mid".
        :param deviation_radius: radial clearance semi-axis [m].
        :param tangential_radius: perpendicular semi-axis [m]; defaults to deviation_radius.
        :param want_indoor: if not None, also require the point's block label
            (topology.block_label) to match this value.
        :param near_far_cutoffs: (near_dist_m, far_dist_m). Clearance is enforced by distance
            directly -- e.g. mid is only accepted within [near_dist_m + clearance, far_dist_m -
            clearance] -- which is exact: any point within `deviation_radius` of a reference
            point that satisfies this cannot cross the boundary, by the triangle inequality.
        """
        assert region_type in ("near", "mid", "far", "near_mid"), f"Unknown region_type: {region_type!r}"
        logger.function("hotspot_region_points start: sector=%d region=%s num_points=%d",
                        sector_idx, region_type, num_points)
        topology = self.topology
        if min_dist_from_site is None:
            min_dist_from_site = float(topology.min_bs_ut_dist)
        if tangential_radius is None:
            tangential_radius = deviation_radius
        bs_xy_np, e1_np, e2_np = topology.sector_basis(sector_idx)
        bs_xy = torch.as_tensor(bs_xy_np, dtype=self.dtype, device=self.device)
        e1 = torch.as_tensor(e1_np, dtype=self.dtype, device=self.device)
        e2 = torch.as_tensor(e2_np, dtype=self.dtype, device=self.device)

        def draw_world(n):
            alpha = torch.rand(n, dtype=self.dtype, device=self.device, generator=self.generator)
            beta = torch.rand(n, dtype=self.dtype, device=self.device, generator=self.generator)
            return bs_xy[None, :] + alpha[:, None] * e1[None, :] + beta[:, None] * e2[None, :]

        def region_mask(xy_np, radial_clearance, tang_clearance):
            membership = topology.hotspot_region_membership(sector_idx, xy_np)
            ok = membership[region_type]
            dist_to_site = np.linalg.norm(xy_np - bs_xy_np[None, :], axis=-1)
            if region_type in ("near", "near_mid"):
                ok = ok & (dist_to_site >= min_dist_from_site + radial_clearance)
            near_cut, far_cut = near_far_cutoffs
            clearance = max(radial_clearance, tang_clearance)
            if region_type in ("near", "near_mid"):
                ok = ok & (dist_to_site <= near_cut - clearance)
            if region_type == "mid":
                ok = ok & (dist_to_site >= near_cut + clearance) & (dist_to_site <= far_cut - clearance)
            if region_type == "far":
                ok = ok & (dist_to_site >= far_cut + clearance)
            return ok

        xy = torch.zeros(num_points, 2, dtype=self.dtype, device=self.device)
        valid = torch.zeros(num_points, dtype=torch.bool, device=self.device)
        relaxed_logged = False
        round_idx = 0
        for round_idx in range(max_rounds):
            if valid.all():
                break
            pending = (~valid).nonzero(as_tuple=True)[0]
            candidates = draw_world(pending.shape[0])
            candidates_np = candidates.detach().cpu().numpy()
            radial_clearance = deviation_radius if round_idx < max_rounds // 2 else 0.0
            tang_clearance = tangential_radius if round_idx < max_rounds // 2 else 0.0
            if radial_clearance == 0.0 and not relaxed_logged:
                logger.warning("hotspot_region_points: sector=%d region=%s falling back to unbuffered "
                              "region membership after %d rounds -- hotspot region may be narrow "
                              "relative to deviation_radius=%.2f/tangential_radius=%.2f",
                              sector_idx, region_type, round_idx, deviation_radius, tangential_radius)
                relaxed_logged = True
            ok_np = region_mask(candidates_np, radial_clearance, tang_clearance)
            if want_indoor is not None:
                ok_np = ok_np & (topology.block_label(candidates_np) == want_indoor)
            ok = torch.as_tensor(ok_np, dtype=torch.bool, device=self.device)
            ok = ok & topology.is_within_coverage(candidates)

            xy[pending[ok]] = candidates[ok]
            valid[pending[ok]] = True

        logger.debug("hotspot_region_points: sector=%d region=%s rounds_used=%d valid=%d/%d",
                    sector_idx, region_type, round_idx + 1, int(valid.sum()), valid.numel())

        # The region itself may genuinely contain zero cells of the requested indoor/
        # outdoor label (small region, minority label) -- not the same failure as the
        # region being too narrow for ANY point. Drop the indoor/outdoor requirement as
        # a last resort, loudly, rather than crashing the whole simulation over it.
        if want_indoor is not None and not valid.all():
            logger.warning("hotspot_region_points: sector=%d region=%s could not satisfy "
                          "want_indoor=%s for %d/%d point(s) after %d rounds -- this region may "
                          "contain no cells of that label. Dropping the indoor/outdoor requirement "
                          "for just those point(s).", sector_idx, region_type, want_indoor,
                          int((~valid).sum()), valid.numel(), max_rounds)
            for round_idx in range(max_rounds):
                if valid.all():
                    break
                pending = (~valid).nonzero(as_tuple=True)[0]
                candidates = draw_world(pending.shape[0])
                candidates_np = candidates.detach().cpu().numpy()
                ok_np = region_mask(candidates_np, 0.0, 0.0)
                ok = torch.as_tensor(ok_np, dtype=torch.bool, device=self.device)
                ok = ok & topology.is_within_coverage(candidates)
                xy[pending[ok]] = candidates[ok]
                valid[pending[ok]] = True

        if not valid.all():
            indoor_note = "" if want_indoor is None else f" AND want_indoor={want_indoor}"
            raise RuntimeError(
                f"hotspot_region_points: could not sample {int((~valid).sum())}/{num_points} valid "
                f"points for sector={sector_idx} region={region_type!r}{indoor_note} after {max_rounds} "
                "rounds, even without the deviation_radius clearance margin -- this hotspot region is "
                "likely too narrow for this sector's real geometry given the current fine-grid "
                "resolution (or too few indoor/outdoor LUT cells of the needed label fall inside it). "
                "Enlarge the region (coarser grid) or shrink deviation_radius rather than silently "
                "using an invalid point."
            )
        logger.function("hotspot_region_points end")
        return xy

    def cluster_centers(self, num_clusters_per_sector: int, min_dist_from_site: float = None):
        """Sample num_clusters_per_sector centers in every sector.

        :param min_dist_from_site: site clearance [m], defaulting to topology.min_bs_ut_dist;
            increase it by the cluster radius to buffer member placement.
        """
        logger.function("cluster_centers start: num_clusters_per_sector=%d", num_clusters_per_sector)

        # Initialization
        topology = self.topology
        num_cells = topology.num_cells
        num_sectors_per_site = topology.num_sectors_per_site
        cell_radius = float(topology.grid.cell_radius.item())
        if min_dist_from_site is None:
            min_dist_from_site = topology.min_bs_ut_dist

        # Sector angular region
        wedge_half_width = math.pi / num_sectors_per_site

        # Generate the requested number of centers in each sector.
        start_xy_list = []
        for site_idx in range(num_cells):
            sector_yaws = topology.bs_orientations[0, site_idx * num_sectors_per_site:
                                                   (site_idx + 1) * num_sectors_per_site, 0]
            site_center = topology.site_loc[site_idx]
            for k in range(num_sectors_per_site):
                centers = site_center.unsqueeze(0).expand(num_clusters_per_sector, -1)
                cluster_xy = self.valid_points(
                    centers, cell_radius,
                    angle_center=float(sector_yaws[k]), angle_half_width=wedge_half_width,
                    min_dist_from_site=min_dist_from_site,
                )
                start_xy_list.extend(tuple(xy) for xy in cluster_xy.tolist())
        logger.debug("cluster_centers: generated %d cluster centers", len(start_xy_list))
        logger.function("cluster_centers end")
        return start_xy_list

    def clustered(self, cluster_centers, members_per_cluster, deviation_radius: float, ut_height: float,
                 cluster_sector: np.ndarray = None, tangential_radius: float = None):
        """Place UE members around cluster centers.

        :param cluster_centers: [num_clusters, 2] center coordinates.
        :param members_per_cluster: shared count or [num_clusters] member counts.
        :param deviation_radius: disk radius [m], or radial semi-axis for ellipses.
        :param cluster_sector: optional [num_clusters] home-sector indices; together
            with tangential_radius, enables ellipses oriented from site to center.
        :output: (ut_loc [num_ut, 3], member_cluster_idx [num_ut]).
        """
        logger.function("clustered start: num_clusters=%d", len(cluster_centers))

        # Initialization
        centers = torch.as_tensor(cluster_centers, dtype=self.dtype, device=self.device)
        num_clusters = centers.shape[0]
        if isinstance(members_per_cluster, int):
            members_per_cluster = [members_per_cluster] * num_clusters

        # Cluster membership indices
        member_cluster_idx = torch.repeat_interleave(
            torch.arange(num_clusters, device=self.device),
            torch.tensor(members_per_cluster, device=self.device),
        )

        # Duplicate each cluster center for its members
        center_per_member = centers[member_cluster_idx]  # [num_ut, 2]

        radial_dir = None
        if cluster_sector is not None:
            site_xy = self.topology.bs_loc[0, :, :2].to(dtype=self.dtype, device=self.device)  # [num_bs, 2]
            sector_t = torch.as_tensor(cluster_sector, device=self.device)[member_cluster_idx]
            site_per_member = site_xy[sector_t]
            radial_vec = center_per_member - site_per_member
            radial_dir = radial_vec / radial_vec.norm(dim=-1, keepdim=True).clamp_min(1e-9)

        # Generate valid UE locations
        xy = self.valid_points(center_per_member, deviation_radius, min_dist_from_site=self.topology.min_bs_ut_dist,
                               radial_dir=radial_dir, tangential_radius=tangential_radius, keep_in_block=True)
        z = torch.full((xy.shape[0], 1), float(ut_height), dtype=self.dtype, device=self.device)

        # Update UE locations
        ut_loc = torch.cat([xy, z], dim=-1)

        logger.debug("clustered: ut_loc shape=%s", tuple(ut_loc.shape))
        logger.function("clustered end")
        return ut_loc, member_cluster_idx
