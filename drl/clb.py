"""Contextual-linear-bandit (CLB) per-sector tilt controller (Vannella et al., IEEE TMC 2024).

Standalone: depends only on numpy and the project logger. Same per-interval loop as
AdaptiveLegacyTiltController (initial_select() / update()), selected by
``algorithms.adaptive_legacy.controller: clb`` in config.yaml.
"""

import numpy as np

from helpers.utils import get_logger

logger = get_logger(__name__)


class ClbTiltController:
    """Contextual-linear-bandit tilt control (Vannella et al., IEEE TMC 2024), same loop as Adaptive Legacy.

    Per sector and interval, the context is x = [1, bad_coverage / bc_threshold, overshoot / os_threshold]
    (Adaptive Legacy's own normalized severities, clipped to [0, severity_clip]) and the action is one of
    {0: uptilt (tilt - step), 1: downtilt (tilt + step), 2: hold}. The reward of the previous action is
    the paper's weighted KPI improvement, the change in network coverage, or the sector's local
    covered-UE change with the common demand effect removed, see ``reward``.
    The reward model is linear in the paper's feature vec(x (x) a); with one-hot actions this is one
    ridge regression of the reward on x per action, so theta is a [3 actions, 3 context] matrix. One model
    is shared by all sectors. The policy is the action with the highest predicted reward.

    Modes:
      active:  epsilon-greedy (epsilon decays by epsilon_decay per interval) and the model is refit
               every interval.
      passive: for the first passive_intervals the actions follow a fixed sampling rule
               (passive_sampling "random" = uniform, "rule" = Adaptive Legacy's thresholds), while the
               model is fit from that data; afterwards the model is frozen and the policy is greedy.

    Rewards:
      kpi:            per-sector weighted improvement of bad-coverage ratio and overshoot (the paper's).
      coverage:       the change in network-wide coverage, the same number for every sector.
      local_centered: the change in covered UEs summed over the sector and its neighbors (UEs handed over
                      between neighbors cancel), minus the mean of that change over all sectors in the same
                      interval. The subtraction removes what moves every sector together (demand changing
                      between intervals) and keeps the part tied to the sector's own neighborhood.

    :ivar tilt_deg: [num_sectors] current electrical tilts [deg].
    :ivar theta: [3, 3] fitted reward model, rows are actions.
    """

    UPTILT, DOWNTILT, HOLD = 0, 1, 2

    def __init__(self, num_sectors: int, initial_tilt_deg: float, theta_min_deg: float, theta_max_deg: float,
                 tilt_step_deg: float, os_threshold: float, bc_threshold: float, mode: str = "active",
                 reward: str = "kpi", w_bc: float = 0.6, w_os: float = 0.4, ridge: float = 1e-3,
                 severity_clip: float = 10.0, epsilon_start: float = 1.0, epsilon_end: float = 0.05,
                 epsilon_decay: float = 0.995, passive_intervals: int = 200,
                 passive_sampling: str = "random", seed: int = 0,
                 neighborhood: np.ndarray = None):
        assert mode in ("active", "passive"), "clb.mode must be 'active' or 'passive'"
        assert reward in ("kpi", "coverage", "local_centered"), \
            "clb.reward must be 'kpi', 'coverage' or 'local_centered'"
        assert reward != "local_centered" or neighborhood is not None, "local_centered needs a neighborhood matrix"
        assert passive_sampling in ("random", "rule"), "clb.passive_sampling must be 'random' or 'rule'"
        self.theta_min_deg, self.theta_max_deg = theta_min_deg, theta_max_deg
        self.tilt_deg = np.full(num_sectors, float(initial_tilt_deg))
        self.tilt_step_deg = tilt_step_deg
        self.os_threshold, self.bc_threshold = os_threshold, bc_threshold
        self.mode, self.reward = mode, reward
        self.w_bc, self.w_os = w_bc, w_os
        self.severity_clip = severity_clip
        self.epsilon_start, self.epsilon_end, self.epsilon_decay = epsilon_start, epsilon_end, epsilon_decay
        self.passive_intervals, self.passive_sampling = passive_intervals, passive_sampling
        self.ridge = ridge
        # [S, S] 0/1 matrix: row s selects the sector and its neighbors (local_centered reward).
        self.neighborhood = None if neighborhood is None else (np.asarray(neighborhood, dtype=float) > 0).astype(float)
        self.rng = np.random.default_rng(seed)
        # Per-action ridge regression sufficient statistics, shared by all sectors.
        self._A = np.stack([ridge * np.eye(3) for _ in range(3)])
        self._b = np.zeros((3, 3))
        self.theta = np.zeros((3, 3))
        self.interval = 0
        self.num_samples = 0
        self._prev_x = None
        self._prev_action = None
        self._prev_valid = None
        self._prev_kpis = None
        self._prev_coverage = None
        self._prev_sector_covered = None
        self.last_actions = np.full(num_sectors, self.HOLD)
        # Diagnostics: per (tilt level, action) sample count and reward sum during learning.
        self._num_tilts = int(round((theta_max_deg - theta_min_deg) / tilt_step_deg)) + 1
        self._diag_n = np.zeros((self._num_tilts, 3))
        self._diag_r = np.zeros((self._num_tilts, 3))
        self._prev_tilt_idx = None

    def initial_select(self) -> np.ndarray:
        """Return initial tilt angles [deg]."""
        return self.tilt_deg

    def _fit(self):
        self.theta = np.stack([np.linalg.solve(self._A[a], self._b[a]) for a in range(3)])

    def _log_diagnostics(self):
        """Log theta (rows: uptilt/downtilt/hold; cols: 1, bc severity, os severity) and mean reward per tilt and action."""
        logger.info("CLB diagnostics @interval %d: samples=%d theta rows=[up,down,hold] cols=[1,bc,os]:\n%s",
                    self.interval, self.num_samples, np.array2string(self.theta, precision=3))
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_r = self._diag_r / self._diag_n
        for t in range(self._num_tilts):
            logger.info("CLB diagnostics tilt=%.0f deg: n[up,down,hold]=%s mean_reward=%s",
                        self.theta_min_deg + t * self.tilt_step_deg, self._diag_n[t].astype(int).tolist(),
                        np.array2string(mean_r[t], precision=3))

    def _learning(self) -> bool:
        return self.mode == "active" or self.interval < self.passive_intervals

    def _rule_actions(self, x):
        """Adaptive Legacy's rule on the normalized severities (threshold crossing is severity > 1)."""
        bc_sev, os_sev = x[:, 1], x[:, 2]
        both = (os_sev > 1) & (bc_sev > 1)
        down = ((os_sev > 1) & ~(bc_sev > 1)) | (both & (os_sev >= bc_sev))
        up = ((bc_sev > 1) & ~(os_sev > 1)) | (both & (os_sev < bc_sev))
        return np.where(down, self.DOWNTILT, np.where(up, self.UPTILT, self.HOLD))

    def update(self, overshoot_per_sector: np.ndarray, per_sector_coverage: np.ndarray,
              has_data: np.ndarray = None, total_coverage: float = None,
              sector_covered: np.ndarray = None) -> np.ndarray:
        """Learn from the previous action's outcome, then choose and apply the next tilt step.

        :param overshoot_per_sector: [num_sectors] overshoot fractions at the tilts now in effect.
        :param per_sector_coverage: [num_sectors] good-coverage fractions of edge UEs (bad = 1 - this).
        :param has_data: optional [num_sectors] bool; False holds that sector's tilt and skips its sample.
        :param total_coverage: network coverage fraction at the tilts now in effect (reward "coverage").
        :param sector_covered: [num_sectors] covered UEs served by each sector (reward "local_centered").
        :output: [num_sectors] updated tilt angles.
        """
        n_os = np.nan_to_num(overshoot_per_sector, nan=0.0)
        r_bc = 1.0 - np.nan_to_num(per_sector_coverage, nan=0.0)
        num_sectors = len(n_os)
        if has_data is None:
            has_data = np.ones(num_sectors, dtype=bool)
        x = np.stack([np.ones(num_sectors),
                      np.clip(r_bc / self.bc_threshold, 0.0, self.severity_clip),
                      np.clip(n_os / self.os_threshold, 0.0, self.severity_clip)], axis=1)

        # Learn: reward of the previous action = improvement from the previous to the current interval.
        if self._prev_x is not None and self._learning():
            valid = self._prev_valid & has_data
            if self.reward == "kpi":
                reward = self.w_bc * (self._prev_kpis[0] - r_bc) + self.w_os * (self._prev_kpis[1] - n_os)
            elif self.reward == "coverage":
                assert total_coverage is not None, "clb.reward='coverage' needs total_coverage"
                reward = np.full(num_sectors, total_coverage - self._prev_coverage)
            else:
                assert sector_covered is not None, "clb.reward='local_centered' needs sector_covered"
                local = self.neighborhood @ (np.asarray(sector_covered, float) - self._prev_sector_covered)
                reward = local - local[valid].mean() if valid.any() else local
            np.add.at(self._diag_n, (self._prev_tilt_idx[valid], self._prev_action[valid]), 1)
            np.add.at(self._diag_r, (self._prev_tilt_idx[valid], self._prev_action[valid]), reward[valid])
            for a in range(3):
                m = valid & (self._prev_action == a)
                if m.any():
                    xs = self._prev_x[m]
                    self._A[a] += xs.T @ xs
                    self._b[a] += xs.T @ reward[m]
            self.num_samples += int(valid.sum())
            self._fit()

        if self.mode == "passive" and self.interval == self.passive_intervals:
            self._log_diagnostics()

        # Choose.
        greedy = np.argmax(x @ self.theta.T, axis=1)
        if self.mode == "active":
            epsilon = max(self.epsilon_end, self.epsilon_start * self.epsilon_decay ** self.interval)
            explore = self.rng.random(num_sectors) < epsilon
            action = np.where(explore, self.rng.integers(0, 3, num_sectors), greedy)
        elif self.interval < self.passive_intervals:
            action = (self.rng.integers(0, 3, num_sectors) if self.passive_sampling == "random"
                      else self._rule_actions(x))
        else:
            action = greedy
        action = np.where(has_data, action, self.HOLD)

        self._prev_tilt_idx = np.rint((self.tilt_deg - self.theta_min_deg) / self.tilt_step_deg).astype(int)
        delta = np.array([-self.tilt_step_deg, self.tilt_step_deg, 0.0])[action]
        self.tilt_deg = np.clip(self.tilt_deg + delta, self.theta_min_deg, self.theta_max_deg)
        self.last_actions = action
        self._prev_x, self._prev_action, self._prev_valid = x, action, has_data.copy()
        self._prev_kpis = (r_bc, n_os)
        self._prev_coverage = total_coverage
        self._prev_sector_covered = None if sector_covered is None else np.asarray(sector_covered, float).copy()
        self.interval += 1
        return self.tilt_deg
