"""Compute downlink SINR, RSRP, coverage, and overshoot from large-scale
channel state and sector tilts. Fast fading is excluded.
"""

from typing import List

import numpy as np
import torch

from ..channel.channel_state import LargeScaleState
from ..antenna.electrical_downtilt import ElectricalDowntilt
from helpers.utils import get_logger

logger = get_logger(__name__)


class KpiManager:
    """Pure function of (channel state, tilt) -> received power/KPIs --
    holds no pooling state of its own.

    :param sector_etilts: One :class:`~helpers.antenna.electrical_downtilt.ElectricalDowntilt`
        per sector, in the same order as the channel model's tx (BS) dimension.
    :param tx_power_w: Total sector transmit power [W].
    :param noise_power_w: Total-bandwidth noise power [W].
    :param bs_xy: [num_sectors, 2] per-sector (x, y) position -- needed for
        overshoot/edge-restricted coverage's UE-to-site distance.
    :param neighbor_ids: [num_sectors, max_neighbors] int, -1-padded --
        from CellularTopology (adjacency is pure site/sector geometry,
        computed there).
    :param max_neighbors: widest neighbor count across all sectors.
    :param sector_adjacency: [num_sectors, num_sectors] bool, symmetric.
    """

    def __init__(self, sector_etilts: List[ElectricalDowntilt], tx_power_w: float,
                noise_power_w: float, bs_xy, neighbor_ids: np.ndarray, max_neighbors: int,
                sector_adjacency: np.ndarray):
        self.sector_etilts = sector_etilts
        self.tx_power_w = tx_power_w
        self.noise_power_w = noise_power_w
        self.bs_xy = bs_xy.detach().cpu().numpy() if hasattr(bs_xy, "detach") else np.asarray(bs_xy)
        self.neighbor_ids = neighbor_ids
        self.max_neighbors = max_neighbors
        self.sector_adjacency = sector_adjacency

    def _rx_power_now(self, state: LargeScaleState) -> np.ndarray:
        """Return received power [batch, sector, ue] at current sector tilts."""
        logger.function("_rx_power_now start")
        num_sectors = len(self.sector_etilts)
        batch, num_ue = state.total_pathloss_db.shape[0], state.total_pathloss_db.shape[2]
        power = torch.zeros(batch, num_sectors, num_ue,
                            dtype=state.total_pathloss_db.dtype, device=state.total_pathloss_db.device)
        for s, etilt in enumerate(self.sector_etilts):
            # Tilt angles
            theta_flat = state.theta_lcs[:, s, :].reshape(-1)
            phi_flat = state.phi_lcs[:, s, :].reshape(-1)

            # Antenna array gain
            gain = etilt.gain_pattern(theta_flat, phi_flat).reshape(batch, num_ue)

            # Path loss linear
            pathloss_lin = 10.0 ** (state.total_pathloss_db[:, s, :] / 10.0)

            # Rx power
            power[:, s, :] = self.tx_power_w * gain / pathloss_lin
        result = power.detach().cpu().numpy()
        logger.debug("_rx_power_now: result shape=%s", result.shape)
        logger.function("_rx_power_now end")
        return result

    def resolve_power_at_tilt(self, state: LargeScaleState, tilt_deg_per_sector) -> np.ndarray:
        """Set sector tilts and return received power [batch, sector, ue]."""
        logger.function("resolve_power_at_tilt start")
        tilt_list = tilt_deg_per_sector.tolist() if hasattr(tilt_deg_per_sector, "tolist") else list(tilt_deg_per_sector)
        for etilt, tilt in zip(self.sector_etilts, tilt_list):
            etilt.set_tilt(tilt)
        power = self._rx_power_now(state)
        logger.function("resolve_power_at_tilt end")
        return power

    def compute_tilt_sector_ue_rx_power(self, state: LargeScaleState, tilt_values=None) -> np.ndarray:
        """Received power [W], numpy. [batch, sector, ue] at current tilts,
        or [tilt, batch, sector, ue] if tilt_values given.

        :param state: A large-scale state (see helpers.channel.channel_state)
        :param tilt_values: candidate downtilts [deg], optional
        """
        logger.function("compute_tilt_sector_ue_rx_power start: tilt_values=%s", tilt_values)
        if tilt_values is None:
            power = self._rx_power_now(state)
            logger.function("compute_tilt_sector_ue_rx_power end")
            return power

        # Sweep: every sector set to the SAME candidate tilt per row.
        rows = []
        for downtilt_deg in tilt_values:
            for etilt in self.sector_etilts:
                etilt.set_tilt(downtilt_deg)
            rows.append(self._rx_power_now(state))
        result = np.stack(rows, axis=0)
        logger.debug("compute_tilt_sector_ue_rx_power: swept table shape=%s", result.shape)
        logger.function("compute_tilt_sector_ue_rx_power end")
        return result

    def _compute_serving_sinr(self, power_w: np.ndarray, sector_axis: int = 1) -> dict:
        """Compute candidate-sector SINR, power in dB, and maximum-RSRP attachment.

        :param power_w: received power [W], with sectors along sector_axis.
        :output: dict with sinr_db and power_db matching power_w.shape, and
            serving_idx with the sector axis removed.
        """
        logger.function("_compute_serving_sinr start")
        total_w = power_w.sum(axis=sector_axis, keepdims=True)
        interference_w = total_w - power_w
        sinr_db = 10.0 * np.log10(power_w / (interference_w + self.noise_power_w))
        power_db = 10.0 * np.log10(power_w)
        serving_idx = power_db.argmax(axis=sector_axis)
        if not np.isfinite(sinr_db).all():
            _bad = np.argwhere(~np.isfinite(sinr_db))
            raise RuntimeError(f"non-finite SINR: {len(_bad)} values, first at index {_bad[0].tolist()} "
                               f"(power {power_w[tuple(_bad[0])]!r})")
        if False:
            logger.warning("_compute_serving_sinr: sinr_db contains %d non-finite value(s)",
                          int((~np.isfinite(sinr_db)).sum()))
        logger.function("_compute_serving_sinr end")
        return {"sinr_db": sinr_db, "power_db": power_db, "serving_idx": serving_idx}

    def resolve_serving_idx_with_hysteresis(self, power_db: np.ndarray, previous_serving_idx: np.ndarray,
                                            hysteresis_db: float, sector_axis: int = 1) -> np.ndarray:
        """Apply an RSRP-offset handover rule without time-to-trigger.

        Keep the previous server unless another sector exceeds its RSRP by more
        than hysteresis_db. A previous index of -1 uses maximum-RSRP attachment.
        The caller owns and updates the attachment history.

        :param power_db: [batch, sector, ue], or equivalent with sector_axis.
        :param previous_serving_idx: [batch, ue] indices, -1 for unassigned UEs.
        :param hysteresis_db: handover RSRP margin [dB].
        :output: [batch, ue] serving-sector indices.
        """
        best_idx = power_db.argmax(axis=sector_axis)
        best_power = np.take_along_axis(power_db, np.expand_dims(best_idx, sector_axis),
                                        axis=sector_axis).squeeze(sector_axis)
        has_prior = previous_serving_idx >= 0
        prev_safe = np.where(has_prior, previous_serving_idx, 0)
        prev_power = np.take_along_axis(power_db, np.expand_dims(prev_safe, sector_axis),
                                        axis=sector_axis).squeeze(sector_axis)
        handover = has_prior & (best_power > prev_power + hysteresis_db)
        return np.where(has_prior, np.where(handover, best_idx, previous_serving_idx), best_idx)

    def compute_ue_kpis(self, power_w: np.ndarray, tilt_idx_per_sector=None,
                        threshold_db: float = None, rsrp_threshold_dbm: float = None,
                        ut_loc: np.ndarray = None, edge_percentile: float = None,
                        distance_threshold_m: float = None, overlap_margin_db: float = None,
                        return_counts: bool = False, return_per_neighbor: bool = False,
                        previous_serving_idx: np.ndarray = None, hysteresis_db: float = None,
                        overshoot_adjacency: np.ndarray = None) -> dict:
        """Compute serving-sector KPIs, coverage, and optional overshoot statistics.

        :param power_w: [batch, sector, ue], or [tilt, batch, sector, ue] when
            tilt_idx_per_sector selects one tilt per sector.
        :param tilt_idx_per_sector: optional [num_sectors] tilt indices.
        :param threshold_db: SINR coverage threshold; None skips coverage.
        :param rsrp_threshold_dbm: optional additional serving-RSRP coverage gate;
            used only when threshold_db is set.
        :param ut_loc: [batch, ue, 3]; required for sector coverage and overshoot.
        :param edge_percentile: optional distance percentile restricting sector
            coverage to its served edge UEs.
        :param distance_threshold_m, overlap_margin_db: both required for overshoot.
        :param overshoot_adjacency: optional [num_sectors, num_sectors] bool; which sectors count as
            neighbors for the overshoot ratio. Default: self.sector_adjacency.
        :param return_counts: include coverage and overshoot numerators/denominators.
        :param previous_serving_idx, hysteresis_db: together enable RSRP-hysteresis
            attachment; otherwise use maximum RSRP.
        :output: dict with sinr_db, rsrp_dbm, serving_idx [batch, ue], plus requested
            network coverage, per-sector coverage/overshoot, and counts.
        """
        logger.function("compute_ue_kpis start: power_w shape=%s", power_w.shape)

        # Resolve a swept table down to one tilt per sector first.
        if tilt_idx_per_sector is not None:
            idx = np.asarray(tilt_idx_per_sector, dtype=int).reshape(1, 1, -1, 1)
            idx = np.broadcast_to(idx, (1,) + power_w.shape[1:])
            power_w = np.take_along_axis(power_w, idx, axis=0)[0]

        num_sectors = power_w.shape[1]

        # Shared signal/interference/SINR core
        core = self._compute_serving_sinr(power_w, sector_axis=1)
        serving_idx = core["serving_idx"]
        if previous_serving_idx is not None and hysteresis_db is not None:
            serving_idx = self.resolve_serving_idx_with_hysteresis(
                core["power_db"], previous_serving_idx, hysteresis_db, sector_axis=1)

        # Reported SINR
        sinr_db = np.take_along_axis(
            core["sinr_db"], serving_idx[:, None, :], axis=1
        ).squeeze(1)

        # RSRP
        best_power_db = np.take_along_axis(
            core["power_db"], serving_idx[:, None, :], axis=1
        ).squeeze(1)
        rsrp_dbm = best_power_db + 30.0

        # Aggregated KPIs
        result = {
            "sinr_db": sinr_db,
            "rsrp_dbm": rsrp_dbm,
            "serving_idx": serving_idx,
        }

        # Overall network coverage
        if threshold_db is not None:
            is_covered = sinr_db > threshold_db
            if rsrp_threshold_dbm is not None:
                is_covered = is_covered & (rsrp_dbm > rsrp_threshold_dbm)
            result["coverage"] = float(np.mean(is_covered))
            logger.debug("compute_ue_kpis: overall coverage=%.4f", result["coverage"])

        # Stop early if UE positions are not available
        if ut_loc is None:
            logger.function("compute_ue_kpis end: no ut_loc, early return")
            return result

        # UE-to-site distance
        dist_to_site = np.linalg.norm(
            ut_loc[:, None, :, :2] - self.bs_xy[None, :, None, :],
            axis=-1,
        )

        # [batch, sector, ue] -- every sector's own power, not just serving
        power_db_full = core["power_db"]

        # Initialization
        if threshold_db is not None:
            per_sector_coverage = np.full(num_sectors, np.nan)
            served_count = np.zeros(num_sectors)
            covered_count = np.zeros(num_sectors)

        compute_overshoot = (
            distance_threshold_m is not None
            and overlap_margin_db is not None
        )

        if compute_overshoot:
            overshoot = np.full(num_sectors, np.nan)
            neighbor_served_count = np.zeros(num_sectors)
            overshoot_hit_count = np.zeros(num_sectors)

            if return_per_neighbor:
                per_neighbor_served = np.zeros(
                    (num_sectors, self.max_neighbors)
                )
                per_neighbor_hit = np.zeros(
                    (num_sectors, self.max_neighbors)
                )

        logger.debug("compute_ue_kpis: num_sectors=%d compute_overshoot=%s return_per_neighbor=%s",
                    num_sectors, compute_overshoot, return_per_neighbor)

        # One main loop over sectors
        for i in range(num_sectors):

            # Per-sector coverage
            if threshold_db is not None:

                # List of served UEs by the sector
                served_by_i = serving_idx == i

                if served_by_i.any():

                    # whole population SINR/RSRP of the sector
                    sinr_i = sinr_db[served_by_i]
                    rsrp_i = rsrp_dbm[served_by_i]

                    # edge restricted SINR/RSRP of the sector
                    if edge_percentile is not None:
                        dist_i = dist_to_site[:, i, :][served_by_i]
                        edge_threshold = np.percentile(
                            dist_i, edge_percentile
                        )
                        edge_mask = dist_i >= edge_threshold
                        sinr_i = sinr_i[edge_mask]
                        rsrp_i = rsrp_i[edge_mask]

                    # coverage of the sector -- SINR gate, plus RSRP gate if given
                    if sinr_i.size > 0:
                        is_covered_i = sinr_i > threshold_db
                        if rsrp_threshold_dbm is not None:
                            is_covered_i = is_covered_i & (rsrp_i > rsrp_threshold_dbm)
                        per_sector_coverage[i] = np.mean(is_covered_i)
                        served_count[i] = sinr_i.size
                        covered_count[i] = np.sum(is_covered_i)

            # Overshoot
            if compute_overshoot:

                # Compare power gap between serving sector and sector i
                power_gap_db = (
                    best_power_db - power_db_full[:, i, :]
                )

                # Check if sector i power is sufficiently close to serving sector
                comparable = (
                    power_gap_db <= overlap_margin_db
                )

                # Check if the UE is far from sector i
                is_far = (
                    dist_to_site[:, i, :] > distance_threshold_m
                )

                # Combined overshoot condition for sector i
                overshoot_condition = comparable & is_far

                # Find neighboring sectors of sector i
                neighbor_ids = np.where(
                    (self.sector_adjacency if overshoot_adjacency is None else overshoot_adjacency)[i]
                )[0]

                # List of UEs served by the neighboring sectors of sector i
                served_by_neighbor = np.isin(
                    serving_idx, neighbor_ids
                )

                # Overall sector overshoot
                if served_by_neighbor.any():

                    # If both conditions are met, overshoot happens
                    hits = overshoot_condition[served_by_neighbor]

                    # Overall sector overshoot
                    overshoot[i] = np.mean(hits)
                    neighbor_served_count[i] = hits.size
                    overshoot_hit_count[i] = np.sum(hits)

                # Per-neighbor overshoot
                if return_per_neighbor:

                    for k in range(self.max_neighbors):

                        # Find neighboring sector k of sector i
                        j = self.neighbor_ids[i, k]

                        if j < 0:
                            continue

                        # List of UEs served by neighboring sector k of sector i
                        served_by_j = serving_idx == j

                        if not served_by_j.any():
                            continue

                        # If both conditions are met, overshoot happens
                        hits = overshoot_condition[served_by_j]

                        # Per neighbor overshoot counts
                        per_neighbor_served[i, k] = hits.size
                        per_neighbor_hit[i, k] = np.sum(hits)

        logger.debug("compute_ue_kpis: main loop over %d sectors done", num_sectors)

        # Save per-sector coverage results
        if threshold_db is not None:
            result["per_sector_coverage"] = per_sector_coverage

            if return_counts:
                result["per_sector_served_count"] = served_count
                result["per_sector_covered_count"] = covered_count
            logger.debug("compute_ue_kpis: per_sector_coverage mean=%.4f",
                        float(np.nanmean(per_sector_coverage)))

        # Save overshoot results
        if compute_overshoot:
            result["overshoot"] = overshoot

            if return_counts:
                result["neighbor_served_count"] = neighbor_served_count
                result["overshoot_hit_count"] = overshoot_hit_count

            # Save per neighbor overshoot results
            if return_per_neighbor:
                result["per_neighbor_served_count"] = per_neighbor_served
                result["per_neighbor_overshoot_hit_count"] = per_neighbor_hit
            logger.debug("compute_ue_kpis: overshoot mean=%.4f", float(np.nanmean(overshoot)))

        logger.function("compute_ue_kpis end")
        return result

