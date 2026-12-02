"""Trainable RNN over a window of recent observations, with a linear readout."""

import torch
from torch import nn


class Rnn(nn.Module):
    """Run a tanh RNN over the last win_len observations.

    persistent=False: the window starts from a zero state and state_in is ignored.
    persistent=True: the window starts from state_in (the caller's stored hidden state
    at the window start, i.e. burn-in) and the final hidden state is returned.
    """

    def __init__(self, input_size: int, output_size: int, units: int, win_len: int,
                persistent: bool = False):
        super().__init__()
        assert win_len >= 1, "Rnn needs win_len >= 1"
        assert not persistent or win_len >= 2, "persistent Rnn needs win_len >= 2"
        self.win_len = win_len
        self.persistent = persistent
        self.rnn = nn.RNN(input_size, units, batch_first=True)
        self.readout = nn.Linear(units, output_size)

    def forward(self, inputs: torch.Tensor, state_in: torch.Tensor, lagged_inputs=None):
        """Return (output, state).

        :param inputs: [batch, input_size] current observation.
        :param state_in: [batch, units] hidden state at the window start when
            persistent; otherwise ignored and passed back unchanged.
        :param lagged_inputs: the win_len - 1 prior observations, most recent first.
        """
        # Sequence, oldest first
        sequence = torch.stack(list(reversed([inputs] + list(lagged_inputs or []))), dim=1)

        # Readout
        if self.persistent:
            _, hidden = self.rnn(sequence, state_in.unsqueeze(0).contiguous())
            return self.readout(hidden[-1]), hidden[-1]
        _, hidden = self.rnn(sequence)
        return self.readout(hidden[-1]), state_in
