"""Windowed Echo State Network with a frozen reservoir and trainable readout.

Each call resets the reservoir, processes the input window, and combines its
final state with recent normalized inputs. Input LayerNorm and readout layers
are trainable. Weights use Xavier initialization; recurrent weights are
masked, spectral-radius scaled, and transposed during the state update.

Reference: H. Jaeger, "The 'echo state' approach to analysing and training
recurrent neural networks", GMD Report 148, 2001.
"""

import logging

import torch
from torch import nn

from algorithm.mlp import Mlp
from helpers.utils import get_logger

logger = get_logger(__name__)


class EchoStateReservoir(nn.Module):
    """Fixed-weight leaky reservoir, reset and unrolled for each input window.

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

        kernel = torch.empty(input_size, units)
        nn.init.xavier_uniform_(kernel)

        recurrent = torch.empty(units, units)
        nn.init.xavier_uniform_(recurrent)
        connectivity_mask = (torch.rand(units, units) <= connectivity).float()
        recurrent = recurrent * connectivity_mask
        max_abs_eig = torch.linalg.eigvals(recurrent).abs().max()
        if max_abs_eig > 0:
            recurrent = recurrent * (spectral_radius / max_abs_eig)

        self.register_buffer("kernel", kernel)
        self.register_buffer("recurrent_kernel", recurrent)
        self.register_buffer("bias", torch.zeros(units) if use_bias else None)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """:param inputs: [batch, seq_len, input_size]
        :output: [batch, units] -- reservoir state at the LAST timestep only.
        """
        logger.function("EchoStateReservoir.forward start: inputs shape=%s", tuple(inputs.shape))
        batch = inputs.shape[0]
        state = inputs.new_zeros(batch, self.units)
        for t in range(inputs.shape[1]):
            pre_activation = inputs[:, t, :] @ self.kernel + state @ self.recurrent_kernel.T
            if self.bias is not None:
                pre_activation = pre_activation + self.bias
            candidate = torch.tanh(pre_activation)
            state = (1.0 - self.leaky) * state + self.leaky * candidate
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("EchoStateReservoir.forward: final state mean=%.4f", state.mean().item())
        logger.function("EchoStateReservoir.forward end: state shape=%s", tuple(state.shape))
        return state


class Wesn(nn.Module):
    """Normalize an input window and combine reservoir state with recent inputs.

    The reservoir is frozen; LayerNorm and readout layers are trainable.
    Readout options:
    - Empty mlp_hidden_sizes: linear readout of [state, recent].
    - "early": concatenate [state, recent] before the Linear/ReLU hidden stack.
    - "late": process state through the hidden stack, then concatenate recent
      inputs before the final linear layer.

    Each entry in mlp_hidden_sizes specifies one hidden-layer width.
    """

    def __init__(self, input_size: int, output_size: int, units: int,
                connectivity: float = 0.1, leaky: float = 1.0,
                spectral_radius: float = 0.9, win_len: int = 0, use_bias: bool = True,
                mlp_hidden_sizes=(), mlp_position: str = "early"):
        super().__init__()
        if mlp_position not in ("early", "late"):
            raise ValueError(f"mlp_position must be 'early' or 'late', got {mlp_position!r}")
        self.win_len = win_len
        self.mlp_hidden_sizes = list(mlp_hidden_sizes)
        self.mlp_position = mlp_position
        self.norm = nn.LayerNorm(input_size)
        self.reservoir = EchoStateReservoir(input_size, units, connectivity, leaky,
                                            spectral_radius, use_bias)
        lag_features = win_len * input_size

        if not self.mlp_hidden_sizes:
            self.readout = nn.Linear(units + lag_features, output_size)
        elif mlp_position == "early":
            self.readout = Mlp(units + lag_features, output_size, self.mlp_hidden_sizes)
        else:  # "late"
            trunk_sizes = [units, *self.mlp_hidden_sizes]
            trunk_layers = []
            for in_size, out_size in zip(trunk_sizes, trunk_sizes[1:]):
                trunk_layers += [nn.Linear(in_size, out_size), nn.ReLU()]
            self.trunk = nn.Sequential(*trunk_layers)
            self.final = nn.Linear(self.mlp_hidden_sizes[-1] + lag_features, output_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """:param inputs: [batch, seq_len, input_size], seq_len >= win_len.
        :output: [batch, output_size]
        """
        logger.function("Wesn.forward start: inputs shape=%s", tuple(inputs.shape))
        if self.win_len > inputs.shape[1]:
            logger.warning("Wesn.forward: win_len=%d exceeds input timesteps=%d",
                          self.win_len, inputs.shape[1])
            raise ValueError(f"win_len ({self.win_len}) cannot be greater than "
                             f"input timesteps ({inputs.shape[1]})")

        inputs = self.norm(inputs)
        reservoir_state = self.reservoir(inputs)

        # Skip connection: concatenate normalized inputs from lag 0 to win_len - 1.
        lagged = [inputs[:, inputs.shape[1] - 1 - k, :] for k in range(self.win_len)]
        logger.debug("Wesn.forward: reservoir_state shape=%s, %d lagged inputs",
                    tuple(reservoir_state.shape), len(lagged))

        if self.mlp_hidden_sizes and self.mlp_position == "late":
            hidden = self.trunk(reservoir_state)
            features = torch.cat([hidden, *lagged], dim=-1) if lagged else hidden
            output = self.final(features)
        else:
            features = torch.cat([reservoir_state, *lagged], dim=-1)
            output = self.readout(features)
        logger.function("Wesn.forward end: output shape=%s", tuple(output.shape))
        return output
