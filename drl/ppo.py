"""Independent per-sector PPO learners with categorical (default) or Gaussian actors.

Categorical actors output a softmax over the action grid's tilts. Gaussian
actors sample a continuous tilt, clamped and floor-quantized to the grid, and
train on the raw sample's Gaussian log probability. Critics are per-sector
(independent) or centralized (neighborhood / full). Each sector's actor updates
after rollout_length decisions, entirely from on-policy rollouts (no replay buffer).

MLP backbones take a single observation; WESN backbones carry a persistent
reservoir state across calls.
"""

import random
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal

from drl.base import MultiAgentPolicy
from algorithm.mlp import Mlp
from algorithm.rnn import Rnn
from algorithm.wesn import Wesn
from helpers.utils import get_logger

logger = get_logger(__name__)

_SEQUENCE_MODELS = ("wesn", "rnn")


class GaussianActor(nn.Module):
    """Gaussian actor with a backbone mean and a learned, state-independent log standard deviation."""

    def __init__(self, mean_net: nn.Module, init_log_std: float):
        super().__init__()
        self.mean_net = mean_net
        self.log_std = nn.Parameter(torch.full((1,), float(init_log_std)))

    def forward(self, inputs):
        mean = self.mean_net(inputs).squeeze(-1)
        std = self.log_std.exp().expand_as(mean)
        return mean, std


class Ppo(MultiAgentPolicy):
    def __init__(
        self,
        num_sectors: int,
        num_features,
        action_grid_deg,
        model: str = "wesn",
        hidden_sizes=(64,),
        wesn=None,
        rnn=None,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        episodic: bool = False,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        entropy_coef_end: float = 0.0,
        entropy_decay_rate: float = 1.0,
        value_coef: float = 0.5,
        rollout_length: int = 32,
        epochs_per_update: int = 4,
        minibatch_size: int = 32,
        init_log_std: float = 0.5,
        action_dist: str = "categorical",
        critic_mode: str = "independent",
        critic_model: str = "mlp",
        critic_update_every: int = 10,
        critic_learning_rate: float = None,
        critic_hidden_sizes=None,
        neighbor_ids=None,
        algorithm_seed: int = 0,
        device: str = "cpu",
        expose_diagnostics: bool = False,
    ):
        """Configure per-sector actors, critics, and on-policy rollouts.

        :param action_grid_deg: ascending, evenly spaced tilt values [deg]; raw
            actions are clamped and floor-quantized to indices in this grid.
        :param model: "mlp", "wesn", or "rnn".
        :param wesn, rnn: keyword arguments forwarded to Wesn / Rnn.
        :param entropy_coef, entropy_coef_end, entropy_decay_rate: entropy bonus for a sector after n
            decisions is max(entropy_coef_end, entropy_coef * entropy_decay_rate ** n), like DQN's epsilon;
            decay_rate 1.0 keeps it constant.
        :param rollout_length: decisions collected per sector before an update.
        :param epochs_per_update, minibatch_size: rollout optimization settings.
        :param init_log_std: initial learned Gaussian log standard deviation.
        :param action_dist: "gaussian" (continuous tilt, clamped and floor-quantized to the grid) or
            "categorical" (softmax over the grid's tilts; the action is the sampled grid index, or
            the argmax in evaluation).
        :param critic_mode: "independent" (own-sector critic, trained jointly with its actor: the
            original behavior), "neighborhood" (per-sector critic on own + up to 2 cross-site
            neighbor states, so input sizes are 1x/2x/3x the state), or "full" (one shared critic
            on all sectors' states concatenated). The two centralized modes train critics
            separately from the actors, every critic_update_every observe() calls, on the
            (critic input, return) pairs collected from completed actor rollouts.
        :param critic_model: critic backbone for the centralized modes; only "mlp" for now.
        :param critic_hidden_sizes: hidden layers of the centralized critics (None: same as hidden_sizes).
            Their input grows with the number of sectors covered, so they may need to be larger.
        :param neighbor_ids: [num_sectors, max_neighbors] int, -1 padded; needed by "neighborhood".
        :param expose_diagnostics: categorical only: fill last_decision_info with the action
            probabilities (q_values slot) and whether a non-argmax tilt was sampled (exploratory).
        :param episodic: whether this problem has true terminal states to stop
            bootstrapping at (e.g. CartPole). False for continuing-control problems
            (e.g. tilt control) -- observe()'s terminal argument is then ignored
            and every transition bootstraps.
        """
        super().__init__()

        self.num_sectors = num_sectors
        num_features_per_sector = (list(num_features) if isinstance(num_features, (list, tuple))
                                   else [num_features] * num_sectors)
        self.num_features = num_features_per_sector

        self.action_grid_deg = np.asarray(action_grid_deg, dtype=float)
        self.num_actions = len(self.action_grid_deg)
        self.theta_min = float(self.action_grid_deg[0])
        self.theta_max = float(self.action_grid_deg[-1])
        self.step = float(self.action_grid_deg[1] - self.action_grid_deg[0]) if self.num_actions > 1 else 1.0

        self.model = model
        sequence_cfg = {"wesn": wesn, "rnn": rnn}.get(model) or {}
        self.win_len = sequence_cfg.get("win_len", 0)
        self.gamma = gamma
        self.episodic = episodic
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.entropy_coef_end = entropy_coef_end
        self.entropy_decay_rate = entropy_decay_rate
        self.sector_decisions = [0] * num_sectors
        self.critic_losses = []
        self.value_coef = value_coef
        self.rollout_length = rollout_length
        self.epochs_per_update = epochs_per_update
        self.minibatch_size = minibatch_size

        self.device = device
        self.expose_diagnostics = expose_diagnostics

        self.rng = random.Random(algorithm_seed)
        torch.manual_seed(algorithm_seed)

        if model == "mlp":
            make_backbone = lambda nf, out: Mlp(nf, out, list(hidden_sizes))
        elif model == "wesn":
            make_backbone = lambda nf, out: Wesn(nf, out, **sequence_cfg)
        elif model == "rnn":
            make_backbone = lambda nf, out: Rnn(nf, out, **sequence_cfg)
        else:
            raise ValueError(f"Unknown model: {model!r}")

        if action_dist not in ("gaussian", "categorical"):
            raise ValueError(f"Unknown action_dist: {action_dist!r}")
        self.categorical = action_dist == "categorical"
        actor_out = self.num_actions if self.categorical else 1
        self.critic_mode = critic_mode
        if critic_mode not in ("independent", "neighborhood", "full"):
            raise ValueError(f"Unknown critic_mode: {critic_mode!r}")
        self.central = critic_mode != "independent"
        self.critic_update_every = int(critic_update_every)
        self._observe_calls = 0

        self.actors = [GaussianActor(make_backbone(num_features_per_sector[s], actor_out), init_log_std).to(device)
                       for s in range(num_sectors)]
        if not self.central:
            self.critics = [make_backbone(num_features_per_sector[s], 1).to(device)
                            for s in range(num_sectors)]
            self.optimizers = [
                torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=learning_rate)
                for actor, critic in zip(self.actors, self.critics)
            ]
        else:
            if critic_model != "mlp":
                raise NotImplementedError("centralized critics support critic_model='mlp' only for now")
            if critic_mode == "neighborhood":
                if neighbor_ids is None:
                    raise ValueError("critic_mode='neighborhood' needs neighbor_ids")
                nb = np.asarray(neighbor_ids, dtype=int)
                self._critic_members = [[s] + [int(n) for n in nb[s] if n >= 0] for s in range(num_sectors)]
            else:
                self._critic_members = [list(range(num_sectors))] * num_sectors
            critic_lr = learning_rate if critic_learning_rate is None else critic_learning_rate
            # One critic per sector (neighborhood) or a single shared critic (full).
            n_critics = num_sectors if critic_mode == "neighborhood" else 1
            self._critic_index = [s if critic_mode == "neighborhood" else 0 for s in range(num_sectors)]
            critic_in_sizes = [sum(num_features_per_sector[m] for m in self._critic_members[s])
                               for s in range(n_critics)]
            critic_hidden = list(hidden_sizes if critic_hidden_sizes is None else critic_hidden_sizes)
            self.critics = [Mlp(critic_in_sizes[i], 1, critic_hidden).to(device) for i in range(n_critics)]
            self.optimizers = [torch.optim.Adam(actor.parameters(), lr=learning_rate) for actor in self.actors]
            self.critic_optimizers = [torch.optim.Adam(c.parameters(), lr=critic_lr) for c in self.critics]
            # (critic input, return) pairs from completed actor rollouts, per critic.
            self._critic_buffer = [[] for _ in range(n_critics)]
            # Critic inputs parallel to self.rollouts.
            self._rollout_critic_in = [[] for _ in range(num_sectors)]

        if self.model in _SEQUENCE_MODELS:
            # Actor/critic reservoirs are never synced, so each needs its own hidden state.
            units = sequence_cfg["units"]
            self._lag_len = max(self.win_len - 1, 0)
            self.actor_hidden_state = [torch.zeros(1, units, device=device) for _ in range(num_sectors)]
            self.critic_hidden_state = [torch.zeros(1, units, device=device) for _ in range(num_sectors)]
            self.lag_cache = [self._zero_lag_deque(s) for s in range(num_sectors)]

        # One pending act() -> observe() transition per sector.
        self._pending = {}
        # Rollout tuples: MLP (state, action, log_prob, value, next_value,
        # reward, done); wesn adds actor/critic state_in, lag_in, obs.
        self.rollouts = [[] for _ in range(num_sectors)]

        num_features_repr = (str(num_features_per_sector[0]) if len(set(num_features_per_sector)) == 1
                             else f"variable {min(num_features_per_sector)}-{max(num_features_per_sector)}")
        logger.info("Ppo constructed: model=%s num_sectors=%d num_features=%s num_actions=%d "
                   "action_grid=[%.2f, %.2f] step=%.3f rollout_length=%d %s device=%s",
                   model, num_sectors, num_features_repr, self.num_actions, self.theta_min, self.theta_max,
                   self.step, rollout_length,
                   f"win_len={self.win_len}" if model in _SEQUENCE_MODELS else "", device)

    def _zero_lag_deque(self, sector):
        return deque([np.zeros(self.num_features[sector], dtype=np.float32) for _ in range(self._lag_len)],
                     maxlen=self._lag_len)

    def end_episode(self):
        """Reset per-sector hidden state and lag cache (wesn model only)."""
        if self.model in _SEQUENCE_MODELS:
            for sector in range(self.num_sectors):
                self.actor_hidden_state[sector] = torch.zeros_like(self.actor_hidden_state[sector])
                self.critic_hidden_state[sector] = torch.zeros_like(self.critic_hidden_state[sector])
                self.lag_cache[sector] = self._zero_lag_deque(sector)

    def _lag_tensors(self, sector):
        """Prior lag cache entries as tensors, most recent first."""
        return [torch.as_tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)
               for o in self.lag_cache[sector]]

    def _quantize(self, raw_deg: float) -> int:
        """Continuous tilt [deg] -> floor-quantized action_grid_deg index."""
        clamped = min(max(raw_deg, self.theta_min), self.theta_max)
        idx = int(np.floor((clamped - self.theta_min) / self.step + 1e-9))
        return int(np.clip(idx, 0, self.num_actions - 1))

    def _obs_tensor(self, sector, observations):
        return torch.as_tensor(observations[sector], dtype=torch.float32, device=self.device).unsqueeze(0)

    def _make_dist(self, out, log_std):
        """Policy distribution from the actor head output [batch, k]: softmax logits or Gaussian mean."""
        if self.categorical:
            return Categorical(logits=out)
        mean = out.squeeze(-1)
        return Normal(mean, log_std.exp().expand_as(mean))

    def _query_actor(self, sector, observations):
        """Policy distribution for one sector's current observation."""
        actor = self.actors[sector]
        obs_t = self._obs_tensor(sector, observations)
        if self.model in _SEQUENCE_MODELS:
            out, _ = actor.mean_net(obs_t, state_in=self.actor_hidden_state[sector],
                                    lagged_inputs=self._lag_tensors(sector))
        else:
            out = actor.mean_net(obs_t)
        return self._make_dist(out, actor.log_std)

    def _critic_input(self, sector, observations):
        """Centralized critic input: the member sectors' states concatenated, as one float32 vector."""
        return np.concatenate([np.asarray(observations[m], dtype=np.float32)
                               for m in self._critic_members[sector]])

    def _central_value(self, sector, observations):
        x = torch.as_tensor(self._critic_input(sector, observations), dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        return self.critics[self._critic_index[sector]](x)

    def _query_critic(self, sector, observations):
        """Value tensor."""
        if self.central:
            return self._central_value(sector, observations)
        critic = self.critics[sector]
        obs_t = self._obs_tensor(sector, observations)
        if self.model in _SEQUENCE_MODELS:
            value, _ = critic(obs_t, state_in=self.critic_hidden_state[sector],
                              lagged_inputs=self._lag_tensors(sector))
            return value
        return critic(obs_t)

    def act(self, observations, training, mask=None, default_action=None):
        logger.function("Ppo.act start: training=%s", training)
        actions = (np.zeros(self.num_sectors, dtype=np.int64) if default_action is None
                  else np.array(default_action, dtype=np.int64).copy())
        self.last_decision_info = {}

        for sector in range(self.num_sectors):
            if mask is not None and not mask[sector]:
                logger.debug("Ppo.act: No meaningful observation, choosing default action")
                continue

            with torch.no_grad():
                dist = self._query_actor(sector, observations)
                if training:
                    raw_action = dist.sample()
                    log_prob = float(dist.log_prob(raw_action).item())
                else:
                    # Use the most likely action (softmax argmax) or the Gaussian mean during evaluation.
                    raw_action = dist.probs.argmax(dim=-1) if self.categorical else dist.mean
                    log_prob = None
                raw_deg = float(raw_action.item())

                if training:
                    value = float(self._query_critic(sector, observations).squeeze().item())
                    critic_in = self._critic_input(sector, observations) if self.central else None
                    if self.model in _SEQUENCE_MODELS:
                        self._pending[sector] = dict(
                            actor_state_in=self.actor_hidden_state[sector],
                            critic_state_in=self.critic_hidden_state[sector],
                            lag_in=list(self.lag_cache[sector]),
                            obs=np.asarray(observations[sector], dtype=np.float32),
                            raw_action=raw_deg, log_prob=log_prob, value=value, critic_in=critic_in)
                    else:
                        self._pending[sector] = dict(state=np.asarray(observations[sector], dtype=np.float32),
                                                     raw_action=raw_deg, log_prob=log_prob, value=value,
                                                     critic_in=critic_in)

            actions[sector] = int(raw_deg) if self.categorical else self._quantize(raw_deg)
            if self.expose_diagnostics and self.categorical:
                # Report action probabilities in the q_values slot; exploratory = sampled a non-argmax tilt.
                probs = dist.probs.squeeze(0)
                self.last_decision_info[sector] = {
                    "epsilon": None, "exploratory": bool(training and actions[sector] != int(probs.argmax())),
                    "q_values": probs.tolist()}
            logger.debug("Ppo.act: sector=%d raw_deg=%.4f -> idx=%d", sector, raw_deg, actions[sector])

        logger.function("Ppo.act end")
        return actions

    def observe(self, observations, actions, rewards, next_observations, terminal, mask=None, training=True):
        logger.function("Ppo.observe start: terminal=%s training=%s", terminal, training)
        num_updated = 0
        num_recorded = 0
        # Non-episodic problems ignore terminal and always bootstrap.
        terminal = bool(terminal) and self.episodic

        for sector in range(self.num_sectors):
            if mask is not None and not mask[sector]:
                self._pending.pop(sector, None)
                continue

            if not training:
                self._pending.pop(sector, None)
                continue

            pending = self._pending.pop(sector, None)
            if pending is None:
                # No training action was recorded for this sector.
                continue

            if self.model in _SEQUENCE_MODELS:
                actor_backbone = self.actors[sector].mean_net
                critic_backbone = None if self.central else self.critics[sector]
                obs_t = torch.as_tensor(pending["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
                next_obs_t = torch.as_tensor(next_observations[sector], dtype=torch.float32,
                                             device=self.device).unsqueeze(0)
                lag_t = [torch.as_tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)
                        for o in pending["lag_in"]]
                next_lag_prior = [obs_t] + lag_t[:-1] if lag_t else []
                with torch.no_grad():
                    _, actor_after = actor_backbone(obs_t, state_in=pending["actor_state_in"], lagged_inputs=lag_t)
                    if self.central:
                        next_value = float(self._central_value(sector, next_observations).squeeze().item())
                    else:
                        _, critic_after = critic_backbone(obs_t, state_in=pending["critic_state_in"], lagged_inputs=lag_t)
                        next_value_t, _ = critic_backbone(next_obs_t, state_in=critic_after, lagged_inputs=next_lag_prior)
                        next_value = float(next_value_t.squeeze().item())
                # Commit live state.
                self.actor_hidden_state[sector] = actor_after.detach()
                if not self.central:
                    self.critic_hidden_state[sector] = critic_after.detach()
                self.lag_cache[sector].appendleft(pending["obs"])
                self.rollouts[sector].append((
                    pending["actor_state_in"], pending["critic_state_in"], pending["lag_in"], pending["obs"],
                    pending["raw_action"], pending["log_prob"], pending["value"], next_value,
                    float(rewards[sector]), terminal,
                ))
                num_recorded += 1
                self.sector_decisions[sector] += 1
                if self.central:
                    self._rollout_critic_in[sector].append(pending["critic_in"])
                if len(self.rollouts[sector]) >= self.rollout_length:
                    self._update(sector)
                    self.rollouts[sector] = []
                    if self.central:
                        self._rollout_critic_in[sector] = []
                    num_updated += 1
                continue

            with torch.no_grad():
                next_state_t = torch.as_tensor(next_observations[sector], dtype=torch.float32,
                                               device=self.device).unsqueeze(0)
                if self.central:
                    next_value = float(self._central_value(sector, next_observations).squeeze().item())
                else:
                    next_value = float(self.critics[sector](next_state_t).squeeze().item())

            self.rollouts[sector].append((
                pending["state"], pending["raw_action"], pending["log_prob"],
                pending["value"], next_value, float(rewards[sector]), terminal,
            ))
            num_recorded += 1
            self.sector_decisions[sector] += 1
            if self.central:
                self._rollout_critic_in[sector].append(pending["critic_in"])

            if len(self.rollouts[sector]) >= self.rollout_length:
                self._update(sector)
                self.rollouts[sector] = []
                if self.central:
                    self._rollout_critic_in[sector] = []
                num_updated += 1

        if self.central and training:
            # Count recorded transitions, not observe() calls: async scheduling calls observe() once per
            # sector per interval, sync once per interval. One "interval" = num_sectors transitions.
            self._observe_calls += int(num_recorded)
            if self.critic_update_every > 0 and self._observe_calls >= self.critic_update_every * self.num_sectors:
                self._observe_calls = 0
                self._update_critics()

        logger.debug("Ppo.observe: sectors_updated=%d", num_updated)
        logger.function("Ppo.observe end")

    def _gae(self, values, next_values, rewards, dones):
        """Generalized advantage estimates and critic targets."""
        advantages = np.zeros(len(values), dtype=float)
        gae = 0.0
        for t in reversed(range(len(values))):
            delta = rewards[t] + self.gamma * next_values[t] * (1.0 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1.0 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages, returns

    def _finish_update_step(self, sector, optimizer, policy_loss, value_loss, entropy):
        """Shared PPO loss/backprop/bookkeeping tail for both _update variants."""
        loss = policy_loss
        if value_loss is not None:
            loss = loss + self.value_coef * value_loss
        entropy_coef = max(self.entropy_coef_end, self.entropy_coef * self.entropy_decay_rate ** self.sector_decisions[sector])
        loss = loss - entropy_coef * entropy
        if not torch.isfinite(loss):
            logger.warning("Ppo._update: sector=%d non-finite loss=%s", sector, loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.step_losses.append(loss.item())
        self.step_loss_sectors.append(sector)

    def _action_targets(self, raw_actions):
        """Stored raw actions as log_prob() inputs: grid indices (long) for categorical, else as is."""
        return raw_actions.long() if self.categorical else raw_actions

    def _stash_critic_data(self, sector, returns):
        """Queue this finished rollout's (critic input, return) pairs for the next critic update."""
        buf = self._critic_buffer[self._critic_index[sector]]
        buf.extend(zip(self._rollout_critic_in[sector], np.asarray(returns, dtype=np.float32)))

    def _update_critics(self):
        """Train each centralized critic on the pairs collected since its last update, then clear them."""
        for i, (critic, optimizer) in enumerate(zip(self.critics, self.critic_optimizers)):
            data = self._critic_buffer[i]
            if not data:
                continue
            x = torch.as_tensor(np.stack([d[0] for d in data]), dtype=torch.float32, device=self.device)
            y = torch.as_tensor(np.asarray([d[1] for d in data]), dtype=torch.float32, device=self.device)
            indices = list(range(len(data)))
            for _ in range(self.epochs_per_update):
                self.rng.shuffle(indices)
                for start in range(0, len(indices), self.minibatch_size):
                    mb = torch.as_tensor(indices[start:start + self.minibatch_size], dtype=torch.long,
                                         device=self.device)
                    loss = torch.nn.functional.mse_loss(critic(x[mb]).squeeze(-1), y[mb])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            self.critic_losses.append(loss.item())
            logger.debug("Ppo._update_critics: critic=%d samples=%d last_loss=%.4f", i, len(data), loss.item())
            self._critic_buffer[i] = []

    def _update(self, sector):
        if self.model in _SEQUENCE_MODELS:
            self._update_wesn(sector)
        else:
            self._update_mlp(sector)

    def _update_mlp(self, sector):
        logger.function("Ppo._update start: sector=%d", sector)
        buf = self.rollouts[sector]
        states, raw_actions, old_log_probs, values, next_values, rewards, dones = zip(*buf)

        values = np.asarray(values, dtype=float)
        next_values = np.asarray(next_values, dtype=float)
        rewards = np.asarray(rewards, dtype=float)
        dones = np.asarray(dones, dtype=float)
        advantages, returns = self._gae(values, next_values, rewards, dones)

        states_t = torch.as_tensor(np.stack(states), dtype=torch.float32, device=self.device)
        raw_actions_t = torch.as_tensor(raw_actions, dtype=torch.float32, device=self.device)
        old_log_probs_t = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        if self.central:
            self._stash_critic_data(sector, returns)
        actor, optimizer = self.actors[sector], self.optimizers[sector]
        critic = None if self.central else self.critics[sector]
        indices = list(range(len(buf)))
        for _ in range(self.epochs_per_update):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), self.minibatch_size):
                mb = indices[start:start + self.minibatch_size]
                mb_t = torch.as_tensor(mb, dtype=torch.long, device=self.device)

                dist = self._make_dist(actor.mean_net(states_t[mb_t]), actor.log_std)
                new_log_probs = dist.log_prob(self._action_targets(raw_actions_t[mb_t]))
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - old_log_probs_t[mb_t])
                surr1 = ratio * advantages_t[mb_t]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages_t[mb_t]
                policy_loss = -torch.min(surr1, surr2).mean()

                if self.central:
                    value_loss = None
                else:
                    value_pred = critic(states_t[mb_t]).squeeze(-1)
                    value_loss = torch.nn.functional.mse_loss(value_pred, returns_t[mb_t])
                self._finish_update_step(sector, optimizer, policy_loss, value_loss, entropy)

        logger.debug("Ppo._update: sector=%d rollout=%d mean_return=%.4f mean_advantage=%.4f",
                    sector, len(buf), float(returns.mean()), float(advantages.mean()))
        logger.function("Ppo._update end: sector=%d", sector)

    def _update_wesn(self, sector):
        logger.function("Ppo._update start: sector=%d (wesn)", sector)
        buf = self.rollouts[sector]
        (actor_state_in, critic_state_in, lag_in, obs, raw_actions, old_log_probs,
         values, next_values, rewards, dones) = zip(*buf)

        values = np.asarray(values, dtype=float)
        next_values = np.asarray(next_values, dtype=float)
        rewards = np.asarray(rewards, dtype=float)
        dones = np.asarray(dones, dtype=float)
        advantages, returns = self._gae(values, next_values, rewards, dones)

        actor_state_in_t = torch.cat(actor_state_in, dim=0)
        critic_state_in_t = torch.cat(critic_state_in, dim=0)
        obs_t = torch.as_tensor(np.stack(obs), dtype=torch.float32, device=self.device)
        lag_in_t = torch.as_tensor(np.stack(lag_in), dtype=torch.float32, device=self.device)
        raw_actions_t = torch.as_tensor(raw_actions, dtype=torch.float32, device=self.device)
        old_log_probs_t = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        lag_len = lag_in_t.shape[1]
        lag_prior = [lag_in_t[:, k, :] for k in range(lag_len)]

        actor_backbone = self.actors[sector].mean_net
        log_std = self.actors[sector].log_std
        critic_backbone = None if self.central else self.critics[sector]
        if self.central:
            self._stash_critic_data(sector, returns)
        optimizer = self.optimizers[sector]
        indices = list(range(len(buf)))
        for _ in range(self.epochs_per_update):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), self.minibatch_size):
                mb = indices[start:start + self.minibatch_size]
                mb_t = torch.as_tensor(mb, dtype=torch.long, device=self.device)
                lag_mb = [x[mb_t] for x in lag_prior]

                out, _ = actor_backbone(obs_t[mb_t], state_in=actor_state_in_t[mb_t], lagged_inputs=lag_mb)
                dist = self._make_dist(out, log_std)
                new_log_probs = dist.log_prob(self._action_targets(raw_actions_t[mb_t]))
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - old_log_probs_t[mb_t])
                surr1 = ratio * advantages_t[mb_t]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages_t[mb_t]
                policy_loss = -torch.min(surr1, surr2).mean()

                if self.central:
                    value_loss = None
                else:
                    value_pred, _ = critic_backbone(obs_t[mb_t], state_in=critic_state_in_t[mb_t], lagged_inputs=lag_mb)
                    value_pred = value_pred.squeeze(-1)
                    value_loss = torch.nn.functional.mse_loss(value_pred, returns_t[mb_t])
                self._finish_update_step(sector, optimizer, policy_loss, value_loss, entropy)

        logger.debug("Ppo._update: sector=%d rollout=%d mean_return=%.4f mean_advantage=%.4f",
                    sector, len(buf), float(returns.mean()), float(advantages.mean()))
        logger.function("Ppo._update end: sector=%d", sector)
