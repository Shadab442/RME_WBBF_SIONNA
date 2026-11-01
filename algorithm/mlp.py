"""Plain MLP Q-network."""

from torch import nn


class Mlp(nn.Module):
    """Feedforward network with Linear/ReLU hidden layers and a linear output.

    Maps [batch, input_size] to [batch, output_size].
    """

    def __init__(self, input_size, output_size, hidden_sizes):
        super().__init__()
        sizes = [input_size, *hidden_sizes]
        layers = []
        for in_size, out_size in zip(sizes, sizes[1:]):
            layers += [nn.Linear(in_size, out_size), nn.ReLU()]
        layers.append(nn.Linear(sizes[-1], output_size))
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.layers(inputs)
