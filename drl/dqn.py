"""Independent Double-DQN learners with separate networks, optimizers,
and replay buffers for each sector.
"""

import logging
import random
from collections import deque

import numpy as np
import torch

from drl.base import MultiAgentPolicy
from drl.replay_buffer import ReplayBuffer
from algorithm.mlp import Mlp
from algorithm.rnn import Rnn
from algorithm.wesn import Wesn
from helpers.utils import get_logger

logger = get_logger(__name__)

_SEQUENCE_MODELS = ("wesn", "rnn")


class Dqn(MultiAgentPolicy):
    def __init__(
        self,
        num_sectors: int,
        num_features: int,
        num_actions: int,
        model: str = "wesn",
        hidden_sizes=(32,),
        wesn=None,
        rnn=None,
        learning_rate: float = 5e-4,
        gamma: float = 0.9,
        episodic: bool = False,
        batch_size: int = 32,
        replay_capacity: int = 10_000,
        train_steps_per_interval: int = 1,
        target_update_steps: int = 50,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay_rate: float = 0.985,
        algorithm_seed: int = 0,
        device: str = "cpu",
        expose_diagnostics: bool = False,
    ):
        """Configure independent per-sector Q-networks.

        :param algorithm_seed: seed for algorithm-side Python and PyTorch randomness.
        :param train_steps_per_interval: gradient steps per sector per observe() call.
        :param expose_diagnostics: compute Q-values on exploratory steps when a
            complete input is available; adds a forward pass on those steps.
        :param model: "mlp", "wesn", or "rnn".
        :param wesn, rnn: keyword arguments forwarded to Wesn / Rnn.
        :param num_features: shared input width or a list of per-sector widths.
        :param episodic: whether this problem has true terminal states to stop
            bootstrapping at (e.g. CartPole). False for continuing-control problems
            (e.g. tilt control) -- observe()'s terminal argument is then ignored
            and every transition bootstraps.
        """
        super().__init__()

        # Initialization

        # I/O parameters
        self.num_sectors = num_sectors
        num_features_per_sector = (list(num_features) if isinstance(num_features, (list, tuple))
                                   else [num_features] * num_sectors)
        self.num_features = num_features_per_sector
        self.num_actions = num_actions

        # RL parameters
        self.target_update_steps = target_update_steps
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_rate = epsilon_decay_rate
        self.gamma = gamma
        self.episodic = episodic

        # Network parameters
        self.model = model
        sequence_cfg = {"wesn": wesn, "rnn": rnn}.get(model) or {}
        self.win_len = sequence_cfg.get("win_len", 0)
        # Persistent RNN: hidden state carried across intervals, replayed with burn-in.
        self.persistent_rnn = model == "rnn" and bool(sequence_cfg.get("persistent", False))
        self.batch_size = batch_size
        self.train_steps_per_interval = train_steps_per_interval

        # Count of valid decision transitions completed per sector 
        self.sector_decision_intervals = np.zeros(num_sectors, dtype=np.int64)

        # Device and diagnostics
        self.device = device
        self.expose_diagnostics = expose_diagnostics

        # Seed algorithm-side randomness.
        self.rng = random.Random(algorithm_seed)
        torch.manual_seed(algorithm_seed)

        # Network constructor for the selected model
        if model == "mlp":
            make_network = lambda nf: Mlp(nf, num_actions, list(hidden_sizes))
        elif model == "wesn":
            make_network = lambda nf: Wesn(nf, num_actions, **sequence_cfg)
        elif model == "rnn":
            make_network = lambda nf: Rnn(nf, num_actions, **sequence_cfg)
        else:
            raise ValueError(f"Unknown model: {model!r}")

        # Policy networks
        self.networks = [make_network(num_features_per_sector[s]).to(device) for s in range(num_sectors)]

        # Target networks
        self.targets = [make_network(num_features_per_sector[s]).to(device) for s in range(num_sectors)]

        # Initialize target networks from policy networks.
        for target, network in zip(self.targets, self.networks):
            target.load_state_dict(network.state_dict())

        # Optimizer
        self.optimizers = [torch.optim.Adam(net.parameters(), lr=learning_rate)
                           for net in self.networks]

        # Replay buffer.
        self.buffers = [ReplayBuffer(replay_capacity, self.rng) for _ in range(num_sectors)]

        # Reservoir hidden state + raw-input lag cache, per sector.
        if self.model in _SEQUENCE_MODELS:
            units = sequence_cfg["units"]
            self._lag_len = max(self.win_len - 1, 0)
            self.hidden_state = [torch.zeros(1, units, device=device) for _ in range(num_sectors)]
            self.lag_cache = [self._zero_lag_deque(s) for s in range(num_sectors)]
            if self.persistent_rnn:
                # Newest-first hidden states h_{t-1}..h_{t-win_len}; [-1] starts the window.
                self.state_hist = [self._zero_state_deque(units) for _ in range(num_sectors)]

        num_features_repr = (str(num_features_per_sector[0]) if len(set(num_features_per_sector)) == 1
                             else f"variable {min(num_features_per_sector)}-{max(num_features_per_sector)}")
        logger.info("Dqn constructed: model=%s num_sectors=%d num_features=%s num_actions=%d "
                   "%s device=%s", model, num_sectors, num_features_repr, num_actions,
                   f"hidden_sizes={hidden_sizes}" if model == "mlp" else f"win_len={self.win_len}",
                   device)

    def _zero_lag_deque(self, sector):
        return deque([np.zeros(self.num_features[sector], dtype=np.float32) for _ in range(self._lag_len)],
                     maxlen=self._lag_len)

    def _zero_state_deque(self, units):
        return deque([torch.zeros(1, units, device=self.device) for _ in range(self.win_len)],
                     maxlen=self.win_len)

    def _state_in(self, sector):
        """Reservoir state, or the stored window-start hidden state for a persistent RNN."""
        return self.state_hist[sector][-1] if self.persistent_rnn else self.hidden_state[sector]

    def end_episode(self):
        """Reset per-sector hidden state and lag cache (wesn model only)."""
        if self.model in _SEQUENCE_MODELS:
            for sector in range(self.num_sectors):
                self.hidden_state[sector] = torch.zeros_like(self.hidden_state[sector])
                self.lag_cache[sector] = self._zero_lag_deque(sector)
                if self.persistent_rnn:
                    self.state_hist[sector] = self._zero_state_deque(self.hidden_state[sector].shape[1])

    def _to_device(self, array, dtype=torch.float32):
        return torch.as_tensor(array, dtype=dtype, device=self.device)

    # Action selection
    def _epsilon(self, sector):
        epsilon = max(self.epsilon_end, self.epsilon_start * self.epsilon_decay_rate ** self.sector_decision_intervals[sector])
        logger.debug("Dqn._epsilon: exploration rate=%s", epsilon)

        return epsilon

    def _compute_q_values(self, sector, network, observations):
        """Q-values for sector's current observation."""
        obs_t = self._to_device(observations[sector]).unsqueeze(0)
        if self.model in _SEQUENCE_MODELS:
            lagged = [self._to_device(o).unsqueeze(0) for o in self.lag_cache[sector]]
            q, _ = network(obs_t, state_in=self._state_in(sector), lagged_inputs=lagged)
            return q
        return network(obs_t)

    # Choose action
    def act(self, observations, training, mask=None, default_action=None):
        logger.function("Dqn.act start: training=%s", training)

        # Action initialization
        actions = (np.zeros(self.num_sectors, dtype=np.int64) if default_action is None
                  else np.array(default_action, dtype=np.int64).copy())
        self.last_decision_info = {}

        for sector, network in enumerate(self.networks):
            # Choose default action if observation is not meaningful
            if mask is not None and not mask[sector]:
                logger.debug("Dqn.act: No meaningful observation, choosing default action")
                continue

            # Exploration probability
            epsilon = self._epsilon(sector) if training else 0.0
            info = {"epsilon": epsilon, "exploratory": False, "q_values": None}

            # Explore with a random action.
            if training and self.rng.random() < epsilon:
                actions[sector] = self.rng.randrange(self.num_actions)
                info["exploratory"] = True
                if self.expose_diagnostics:
                    with torch.no_grad():
                        q = self._compute_q_values(sector, network, observations)
                    info["q_values"] = q.squeeze(0).cpu().numpy()
                self.last_decision_info[sector] = info
                logger.debug("Dqn.act: choosing random action")
                continue

            # Select the highest-valued action.
            with torch.no_grad():
                q = self._compute_q_values(sector, network, observations)
            logger.debug("Dqn.act: choosing model based action")
            actions[sector] = int(q.argmax(1).item())
            info["q_values"] = q.squeeze(0).cpu().numpy()
            self.last_decision_info[sector] = info

        logger.function("Dqn.act end")
        return actions

    # Observe
    def observe(self, observations, actions, rewards, next_observations, terminal, mask=None, training=True):
        logger.function("Dqn.observe start: terminal=%s training=%s", terminal, training)
        num_trained = 0
        num_synced = 0

        for sector, buffer in enumerate(self.buffers):
            # Check if this observation is meaningful
            if mask is not None and not mask[sector]:
                continue  # not a real transition -- discard rather than learn from it

            # Record always, even off-policy, to keep WESN history current.
            terminal_flag = float(terminal) if self.episodic else 0.0
            if self.model in _SEQUENCE_MODELS:
                network = self.networks[sector]
                obs_t = self._to_device(observations[sector]).unsqueeze(0)
                state_in = self._state_in(sector)
                lag_items = list(self.lag_cache[sector])
                lag_in = (np.stack(lag_items) if lag_items
                         else np.zeros((0, self.num_features[sector]), dtype=np.float32))
                lagged = [self._to_device(o).unsqueeze(0) for o in lag_items]
                with torch.no_grad():
                    _, state_after = network(obs_t, state_in=state_in, lagged_inputs=lagged)
                stored_state = (torch.cat([self.state_hist[sector][-1], self.state_hist[sector][-2]], dim=0)
                                if self.persistent_rnn else state_in.squeeze(0))  # [2, units] window starts at t, t+1
                buffer.add(stored_state.cpu().numpy(), lag_in, observations[sector], actions[sector],
                          rewards[sector], next_observations[sector], terminal_flag)
                if self.persistent_rnn:
                    self.state_hist[sector].appendleft(state_after.detach())
                else:
                    self.hidden_state[sector] = state_after.detach()
                self.lag_cache[sector].appendleft(np.asarray(observations[sector], dtype=np.float32))
            else:
                buffer.add(observations[sector], actions[sector], rewards[sector],
                          next_observations[sector], terminal_flag)
            logger.debug("Dqn.observe: Observation: %s, Action: %s, Reward: %s, Next Observation: %s",
                        observations[sector], actions[sector], rewards[sector], next_observations[sector])

            if not training:
                continue  # state recorded above; no learning/counters below

            # Update training step
            self.sector_decision_intervals[sector] += 1
            logger.debug("Dqn.observe: sector=%d decision_interval=%d",
                        sector, self.sector_decision_intervals[sector])

            # Run training
            if len(buffer) >= self.batch_size:
                for _ in range(self.train_steps_per_interval):
                    self._learn(sector)
                num_trained += 1

            # Sync target Q network
            if self.sector_decision_intervals[sector] % self.target_update_steps == 0:
                self.targets[sector].load_state_dict(self.networks[sector].state_dict())
                num_synced += 1

        logger.debug("Dqn.observe: sectors_trained=%d sectors_synced=%d", num_trained, num_synced)
        logger.function("Dqn.observe end")

    @staticmethod
    def _stateful_q(network, state_in, obs, history):
        """Q-values and the updated reservoir state.

        :param history: [batch, win_len - 1, features] prior observations, newest first.
        """
        lagged = list(history.unbind(dim=1)) if history.shape[1] > 0 else []
        return network(obs, state_in=state_in, lagged_inputs=lagged)

    # Gradient step
    def _learn(self, sector):
        logger.function("Dqn._learn start: sector=%d", sector)
        network, target = self.networks[sector], self.targets[sector]
        sample = self.buffers[sector].sample(self.batch_size)

        if self.model in _SEQUENCE_MODELS:
            state_in, lag_in, obs, actions, rewards, next_obs, dones = sample
        else:
            obs, actions, rewards, next_obs, dones = sample

        obs_t, next_t = self._to_device(obs), self._to_device(next_obs)
        actions_t = self._to_device(actions, torch.long).view(-1, 1)
        rewards_t = self._to_device(rewards).view(-1)
        dones_t = self._to_device(dones).view(-1)

        if self.model in _SEQUENCE_MODELS:
            state_in_t, lag_in_t = self._to_device(state_in), self._to_device(lag_in)
            # History preceding next_t: drop the oldest prior, prepend obs_t.
            history_next = (torch.cat([obs_t.unsqueeze(1), lag_in_t[:, :-1, :]], dim=1)
                            if lag_in_t.shape[1] > 0 else lag_in_t)

            if self.persistent_rnn:
                # Burn in from the stored window-start state; the next window starts at the second stored state.
                q, _ = self._stateful_q(network, state_in_t[:, 0], obs_t, lag_in_t)
                next_state = state_in_t[:, 1]
            else:
                q, state_after = self._stateful_q(network, state_in_t, obs_t, lag_in_t)
                next_state = state_after.detach()

            with torch.no_grad():
                state_after_detached = next_state
                # Policy selects the next action from its own advanced state.
                next_policy_q, _ = self._stateful_q(network, state_after_detached, next_t, history_next)
                # Target evaluates it, reusing state_after -- target/policy reservoirs
                # are frozen and kept identical by load_state_dict syncing.
                next_target_q, _ = self._stateful_q(target, state_after_detached, next_t, history_next)
        else:
            q = network(obs_t)
            with torch.no_grad():
                next_policy_q = network(next_t)
                next_target_q = target(next_t)

        # Q value udpate
        chosen_q = q.gather(1, actions_t).squeeze(1)
        with torch.no_grad():
            next_actions = next_policy_q.argmax(1, keepdim=True)
            next_q = next_target_q.gather(1, next_actions).squeeze(1)
            target_q = rewards_t + self.gamma * (1.0 - dones_t) * next_q

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("_learn: sector=%d chosen_q mean=%.4f target_q mean=%.4f",
                        sector, chosen_q.mean().item(), target_q.mean().item())

        # Loss computation
        loss = torch.nn.functional.smooth_l1_loss(chosen_q, target_q)

        if not torch.isfinite(loss):
            logger.warning("_learn: sector=%d non-finite loss=%s", sector, loss.item())

        # Update weights
        self.optimizers[sector].zero_grad()
        loss.backward()
        self.optimizers[sector].step()

        logger.debug("_learn: sector=%d optimizer step done, loss=%.4f", sector, loss.item())

        # Record losses
        self.step_losses.append(loss.item())
        self.step_loss_sectors.append(sector)
        logger.function("Dqn._learn end: sector=%d loss=%.4f", sector, loss.item())
