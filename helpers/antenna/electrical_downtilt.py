#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Electrical downtilt (3GPP TR 38.901, clause 7.3.1) for a single-port antenna array."""

import logging
from typing import Union

import torch

from sionna.phy import PI, SPEED_OF_LIGHT
from sionna.phy.channel.tr38901 import PanelArray, Antenna, AntennaArray
from helpers.utils import get_logger

logger = get_logger(__name__)


WINDOWS = ("rectangular", "hanning")


class ElectricalDowntilt:
    """Single-column electrical steering per 3GPP TR 38.901, clause 7.3.1.

    Uniform excitation follows equation (7.3-1):
        w_m = exp(-j*2*pi*(m-1)*d_V/lambda*cos(theta_etilt)) / sqrt(M)

    The optional Hanning taper reduces sidelobes at the cost of mainlobe gain
    and width. Both tapers have unit total excitation power.

    :param array: single-column, single-polarization Sionna antenna array.
    :param carrier_frequency: carrier frequency [Hz].
    :param downtilt_deg: electrical tilt [deg]; zero is boresight, positive is
        down. Internally theta_etilt = 90 + downtilt_deg.
    :param window: "rectangular" (uniform) or "hanning" amplitude taper.
    """

    def __init__(
        self,
        array: Union[PanelArray, Antenna, AntennaArray],
        carrier_frequency: float,
        downtilt_deg: float = 0.0,
        window: str = "rectangular",
    ):
        assert array.num_cols_per_panel == 1, \
            "ElectricalDowntilt implements TR 38.901 eq. (7.3-1) for a single " \
            "vertical column (num_cols_per_panel == 1); got a 2D panel."
        assert array.polarization == 'single', \
            "ElectricalDowntilt currently only supports single polarization."
        assert window in WINDOWS, f"window must be one of {WINDOWS}; got {window!r}."

        self.array = array
        self.window = window
        wavelength = SPEED_OF_LIGHT / carrier_frequency
        # Element z-positions [multiples of wavelength] (array.ant_pos is in meters)
        self._element_pos_z = array.ant_pos[:, 2] / wavelength
        self._amplitude = self._compute_amplitude()
        self.set_tilt(downtilt_deg)

    def _compute_amplitude(self) -> torch.Tensor:
        """Return real element amplitudes normalized to unit total power."""
        logger.function("_compute_amplitude start: window=%s", self.window)
        dtype, device = self._element_pos_z.dtype, self._element_pos_z.device
        num_elements = self.num_elements
        if self.window == "rectangular":
            amplitude = torch.ones(num_elements, dtype=dtype, device=device)
        elif self.window == "hanning":
            # A non-periodic two-element Hann window is all zeros and cannot be normalized.
            assert num_elements >= 3, \
                f"window='hanning' needs >=3 antenna elements (got {num_elements}); a 2-element Hann " \
                "window is all-zero and normalizing it yields NaN gains"
            amplitude = torch.hann_window(num_elements, periodic=False, dtype=dtype, device=device)
        normalized = amplitude / torch.sqrt(torch.sum(amplitude ** 2))
        logger.debug("_compute_amplitude: normalized amplitude shape=%s", tuple(normalized.shape))
        logger.function("_compute_amplitude end")
        return normalized

    def set_tilt(self, downtilt_deg: float) -> None:
        """Set the electrical downtilt [degrees; 0 = boresight, + = down, - = up]"""
        logger.debug("set_tilt: %.2f -> %.2f deg", self._downtilt_deg if hasattr(self, "_downtilt_deg") else float("nan"),
                    downtilt_deg)
        self._downtilt_deg = float(downtilt_deg)

    @property
    def num_elements(self) -> int:
        """Number of elements M in the array"""
        return self.array.num_ant

    @property
    def downtilt_deg(self) -> float:
        """Current electrical downtilt [degrees; 0 = boresight, + = down, - = up]"""
        return self._downtilt_deg

    @property
    def theta_etilt_deg(self) -> float:
        """Return the TR 38.901 zenith steering angle [deg]; boresight is 90 degrees."""
        return 90.0 + self._downtilt_deg

    def weights(self) -> torch.Tensor:
        """Return complex element weights combining steering phase and normalized taper."""
        logger.function("weights start: theta_etilt_deg=%.2f", self.theta_etilt_deg)
        theta_etilt = torch.tensor(
            self.theta_etilt_deg * PI / 180.0,
            dtype=self._element_pos_z.dtype, device=self._element_pos_z.device)
        phase = -2 * PI * self._element_pos_z * torch.cos(theta_etilt)
        w = self._amplitude * torch.exp(1j * phase)
        logger.function("weights end: shape=%s", tuple(w.shape))
        return w

    def array_factor(self, theta: torch.Tensor) -> torch.Tensor:
        """Return squared array-factor magnitude at zenith angle theta [rad].

        The rectangular taper has peak gain M at the steering angle. A Hanning
        taper lowers the peak gain and sidelobes.
        """
        logger.function("array_factor start: theta shape=%s", tuple(theta.shape))
        theta = theta.to(dtype=self._element_pos_z.dtype, device=self._element_pos_z.device)
        w = self.weights()
        phase = 2 * PI * self._element_pos_z[:, None] * torch.cos(theta)[None, :]
        steering = torch.exp(1j * phase)
        af = torch.sum(w[:, None] * steering, dim=0)
        result = torch.abs(af) ** 2
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("array_factor: peak gain=%.4f", result.max().item())
        logger.function("array_factor end")
        return result

    def gain_pattern(self, theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """Return element-pattern gain times array-factor gain in linear units.

        Azimuth phi affects only the element pattern for this single-column array.
        """
        logger.function("gain_pattern start: theta shape=%s phi shape=%s", tuple(theta.shape), tuple(phi.shape))
        f_theta, f_phi = self.array.ant_pol1.field(theta, phi)
        element_gain = f_theta ** 2 + f_phi ** 2
        result = element_gain * self.array_factor(theta)
        logger.function("gain_pattern end: shape=%s", tuple(result.shape))
        return result
