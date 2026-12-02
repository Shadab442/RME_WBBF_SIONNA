"""Large-scale channel state and LOS persistence, both reaching into Sionna's
private channel-model internals (_scenario, _lsp_sampler, _lsp) -- kept in one
file so that dependency is documented and visible in a single place.

LargeScaleChannel: pathloss + shadow fading + local-frame LOS angles, read
from Sionna's cached topology and LSP samples without resampling. LOS angles
are converted to each antenna's local frame using Sionna's coordinate
transform (3GPP TR 38.901 equations 7.1-7 and 7.1-8).

LosStatePersistence: optional, stateful override that holds LOS/NLOS states
while cluster reference points remain unchanged, following the mobility
hold/jump structure rather than the full correlated spatial-field procedure
in 3GPP TR 38.901 section 7.6.3. A reference-point jump accepts fresh Sionna
LOS draws for its members; member motion within a holding cluster does not
trigger a redraw. Enable through channel.los_state_persistence_enabled.
"""

import logging
from dataclasses import dataclass

import numpy as np
import torch

from sionna.phy.channel.tr38901 import SystemLevelChannel
from sionna.phy.channel.utils import deg_2_rad
from helpers.utils import get_logger

logger = get_logger(__name__)


@dataclass
class LargeScaleState:
    """Pathloss, shadow fading, and local-frame LOS angles at current positions.

    :ivar total_pathloss_db: [batch, num_sectors, num_ue] total loss [dB].
    :ivar theta_lcs: same shape, local zenith angles [rad].
    :ivar phi_lcs: same shape, local azimuth angles [rad].
    """
    total_pathloss_db: torch.Tensor
    theta_lcs: torch.Tensor
    phi_lcs: torch.Tensor


class LargeScaleChannel:
    """Wraps a Sionna channel model, exposing only its large-scale (pathloss
    + shadow fading + LOS angle) state

    :param channel_model: A Sionna tr38901 channel model (UMi/UMa/RMa).
    """

    def __init__(self, channel_model: SystemLevelChannel):
        self.channel_model = channel_model

    def generate_state(self, los: torch.Tensor = None, sf_db: torch.Tensor = None,
                       depth_2d_in: torch.Tensor = None) -> LargeScaleState:
        """Read large-scale state at the current topology without resampling.

        Shadow fading comes from cached _lsp.sf, updated by set_topology(). Apply
        unity gain when shadow fading is disabled, matching Sionna's fast-fading
        pipeline, since the cached sample itself does not honor that flag.

        Optional overrides (used for radio-map cells): los [batch, num_bs, num_ut] bool,
        sf_db [batch, num_bs, num_ut] dB shadowing, depth_2d_in indoor depth. Without them,
        Sionna's own draws are used.
        """
        logger.function("LargeScaleChannel.generate_state start")
        scenario = self.channel_model._scenario
        if depth_2d_in is not None:
            scenario._update_attr("_distance_2d_in", depth_2d_in)
            scenario._update_attr("_distance_2d_out", scenario.distance_2d - depth_2d_in)
            d3_in = (depth_2d_in / scenario.distance_2d) * scenario.distance_3d
            scenario._update_attr("_distance_3d_in", d3_in)
            scenario._update_attr("_distance_3d_out", scenario.distance_3d - d3_in)
        if los is not None:
            scenario._update_attr("_los", los)
        if los is not None or depth_2d_in is not None:
            scenario._compute_lsp_log_mean_std()
            scenario._compute_pathloss_basic()
        pathloss_db = self.channel_model._lsp_sampler.sample_pathloss()  # [batch, num_bs, num_ue]
        if sf_db is not None:
            shadow_fading_db = sf_db
        else:
            sf = self.channel_model._lsp.sf
            if not scenario.shadow_fading_enabled:
                sf = torch.ones_like(sf)
            # Shadow fading is a linear power gain, so subtract its dB value from pathloss.
            shadow_fading_db = 10.0 * torch.log10(sf)
        total_pathloss_db = pathloss_db - shadow_fading_db
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("generate_state: total_pathloss_db mean=%.2f min=%.2f max=%.2f",
                        total_pathloss_db.mean().item(), total_pathloss_db.min().item(),
                        total_pathloss_db.max().item())

        theta_lcs, phi_lcs = self.channel_model._cir_sampler._gcs_to_lcs(
            scenario.bs_orientations.unsqueeze(2),  # [batch, num_bs, 1, 3]
            deg_2_rad(scenario.los_zod), deg_2_rad(scenario.los_aod),
        )
        logger.debug("generate_state: theta_lcs shape=%s phi_lcs shape=%s",
                    tuple(theta_lcs.shape), tuple(phi_lcs.shape))
        logger.function("LargeScaleChannel.generate_state end")
        return LargeScaleState(total_pathloss_db, theta_lcs, phi_lcs)


class LosStatePersistence:
    """Persist per-link LOS states until each UE's cluster reference point changes."""

    def __init__(self):
        self._los_state = None    # [batch, num_bs, num_ut] bool, persisted link states
        self._last_ref_xy = None  # [num_clusters, 2] float, reference points at the last update

    def apply(self, channel_model, member_group_idx: np.ndarray, ref_xy: np.ndarray) -> None:
        """Restore held-cluster LOS states after set_topology(..., los=None).

        Refresh pathloss and LSP correlation/samples after an override so they agree
        with the restored LOS states. This uses Sionna's private channel caches.

        :param channel_model: channel with freshly updated topology and LSP samples.
        :param member_group_idx: [num_ut] cluster indices.
        :param ref_xy: [num_clusters, 2] reference points for the measured positions,
            before advancing mobility.
        """
        scenario = channel_model._scenario
        fresh_los = scenario._los  # [batch, num_bs, num_ut] bool, just (re)drawn by set_topology
        if self._last_ref_xy is None:
            # Initialize from the first draw.
            self._los_state = fresh_los.clone()
            self._last_ref_xy = ref_xy.copy()
            return

        cluster_moved = ~np.all(ref_xy == self._last_ref_xy, axis=-1)  # [num_clusters] -- jumped this interval
        hold = ~cluster_moved[member_group_idx]  # [num_ut] -- True: retain the previous state
        hold_t = torch.as_tensor(hold, device=fresh_los.device).view(1, 1, -1)
        merged = torch.where(hold_t, self._los_state, fresh_los)

        if torch.equal(merged, fresh_los):
            # Restoring held states made no change; retain the fresh LSP samples.
            self._los_state = merged.clone()
            self._last_ref_xy = ref_xy.copy()
            return

        scenario._update_attr("_los", merged)
        scenario._compute_lsp_log_mean_std()
        scenario._compute_pathloss_basic()
        # Refresh LSP correlations and samples after restoring LOS states.
        channel_model._lsp_sampler.topology_updated_callback()
        if not channel_model._always_generate_lsp:
            channel_model._lsp = channel_model._lsp_sampler()

        self._los_state = merged.clone()
        self._last_ref_xy = ref_xy.copy()
