"""Echo State Network: frozen reservoir, trainable readout.

Callers must pre-normalize inputs.

Reference: H. Jaeger, "The 'echo state' approach to analysing and training
recurrent neural networks", GMD Report 148, 2001.
"""

import torch
from torch import nn

from helpers.utils import get_logger

logger = get_logger(__name__)


class EchoStateReservoir(nn.Module):
    """Fixed-weight leaky reservoir, updated one step at a time from a
    persistent state carried by the caller across calls.

    :ivar kernel: [input_size, units] frozen Xavier input weights.
    :ivar recurrent_kernel: [units, units] frozen sparse, spectral-radius-scaled
        weights; transposed in forward().
    :ivar bias: [units] zero bias, or None.
    """

    def __init__(self, input_size: int, units: int, connectivity: float = 0.1,
                leaky: float = 1.0, spectral_radius: float = 0.9, use_bias: bool = True):
        super().__init__()
        self.units = units
        self.leaky = leaky

        # Input weights
        kernel = torch.empty(input_size, units)
        nn.init.xavier_uniform_(kernel)

        # Recurrent weights
        recurrent = torch.empty(units, units)
        nn.init.xavier_uniform_(recurrent)
        connectivity_mask = (torch.rand(units, units) <= connectivity).float()
        recurrent = recurrent * connectivity_mask
        max_abs_eig = torch.linalg.eigvals(recurrent).abs().max()
        if max_abs_eig > 0:
            recurrent = recurrent * (spectral_radius / max_abs_eig)

        # Register buffers
        self.register_buffer("kernel", kernel)
        self.register_buffer("recurrent_kernel", recurrent)
        self.register_buffer("bias", torch.zeros(units) if use_bias else None)

    def forward(self, inputs: torch.Tensor, state_in: torch.Tensor) -> torch.Tensor:
        """One leaky-integration update from state_in.

        :param inputs: [batch, input_size] observation or stacked observation window.
        :param state_in: [batch, units] reservoir state carried by the caller.
        :output: [batch, units] updated state.
        """
        pre_activation = inputs @ self.kernel + state_in @ self.recurrent_kernel.T
        if self.bias is not None:
            pre_activation = pre_activation + self.bias
        candidate = torch.tanh(pre_activation)
        return (1.0 - self.leaky) * state_in + self.leaky * candidate


class Wesn(nn.Module):
    """Frozen reservoir with a trainable linear readout of [state, recent inputs]."""

    def __init__(self, input_size: int, output_size: int, units: int,
                connectivity: float = 0.1, leaky: float = 1.0,
                spectral_radius: float = 0.9, win_len: int = 0, use_bias: bool = True,
                input_res_branch_windowing: bool = False):
        super().__init__()
        self.win_len = win_len
        self.input_res_branch_windowing = input_res_branch_windowing
        if input_res_branch_windowing:
            assert win_len >= 1, "input_res_branch_windowing=True needs win_len >= 1"
        # Reservoir
        reservoir_input_size = win_len * input_size if input_res_branch_windowing else input_size
        self.reservoir = EchoStateReservoir(reservoir_input_size, units, connectivity, leaky,
                                            spectral_radius, use_bias)
        lag_features = win_len * input_size

        # Readout
        self.readout = nn.Linear(units + lag_features, output_size)

    def forward(self, inputs: torch.Tensor, state_in: torch.Tensor, lagged_inputs=None):
        """One-step update, return (output, new_state).

        :param inputs: [batch, input_size] single observation.
        :param state_in: [batch, units] reservoir state carried by the caller.
        :param lagged_inputs: the win_len - 1 prior raw observations
            (inputs itself is lag 0, prepended automatically), most recent first.
        """
        logger.function("Wesn.forward start: inputs shape=%s", tuple(inputs.shape))

        lagged = [inputs] + list(lagged_inputs or [])
        reservoir_input = torch.cat(lagged, dim=-1) if self.input_res_branch_windowing else inputs
        state = self.reservoir(reservoir_input, state_in=state_in)

        # Readout
        output = self.readout(torch.cat([state, *lagged], dim=-1))

        logger.function("Wesn.forward end: output shape=%s", tuple(output.shape))

        return output, state
