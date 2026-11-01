"""Multi-agent policy interface for per-sector tilt indices."""

from abc import ABC, abstractmethod


class TiltPolicy(ABC):
    """Per-sector discrete-action policy contract.

    :ivar step_losses: training losses in append order; empty if no training occurs.
    :ivar step_loss_sectors: sector index for each entry in step_losses.
    :ivar last_decision_info: optional per-sector diagnostics from the last act()
        call: epsilon, exploratory, and q_values. Q-values may be None.
    """

    def __init__(self):
        self.step_losses = []
        self.step_loss_sectors = []
        self.last_decision_info = {}

    @abstractmethod
    def act(self, observations, training, mask=None, default_action=None):
        """Select one tilt index per sector.

        :param observations: [num_sectors, num_features] observations.
        :param training: enable the policy's training-time action selection.
        :param mask: optional [num_sectors] bool; False uses default_action.
        :param default_action: optional [num_sectors] indices; defaults to zeros.
        :output: [num_sectors] integer action indices.
        """

    @abstractmethod
    def observe(self, observations, actions, rewards, next_observations, terminal, mask=None, training=True):
        """Record completed per-sector transitions and optionally train.

        :param observations, next_observations: [num_sectors, num_features].
        :param actions: [num_sectors] integer tilt indices.
        :param rewards: [num_sectors] rewards.
        :param terminal: True when there is no valid next state to bootstrap from.
        :param mask: optional [num_sectors] bool; False discards the transition.
        :param training: enable learning and training counters. False still updates
            observation history for policies that maintain it.
        """

    def end_episode(self):
        """Optional episode-boundary hook; no-op by default."""

    @abstractmethod
    def save(self, path):
        """Persist learned parameters (if any) to path."""
