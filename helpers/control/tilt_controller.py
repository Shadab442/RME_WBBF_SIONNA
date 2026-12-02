"""Per-sector electrical tilt controllers.

Adaptive Legacy uses coverage and overshoot thresholds. RLTiltController
connects simulation observations and rewards to DQN, PPO, or random policies,
with separate decide()/learn() calls and a combined update() convenience method.
"""

import numpy as np

from helpers.utils import get_logger

logger = get_logger(__name__)


class TiltController:
    """Base interface for selecting initial tilts and updating them over time."""

    def initial_select(self, *args, **kwargs):
        raise NotImplementedError

    def update(self, *args, **kwargs):
        raise NotImplementedError


class AdaptiveLegacyTiltController(TiltController):
    """Reactive tilt control inspired by rule-based RET (Buenestado et al., 2017).

    Increase downtilt for excessive overshoot; decrease it for poor edge
    coverage. When both thresholds are exceeded, act on the larger normalized
    severity (value / threshold). Otherwise hold the current tilt.

    Inputs are overshoot and edge-coverage fractions from KpiManager; the rule
    uses direct thresholds without fuzzy membership functions.

    :ivar tilt_deg: [num_sectors] current electrical tilts [deg].
    """

    def __init__(
        self,
        num_sectors: int,
        initial_tilt_deg: float,
        theta_min_deg: float,
        theta_max_deg: float,
        distance_threshold_m: float,
        coverage_threshold_db: float,
        overlap_margin_db: float,
        edge_percentile: float,
        tilt_step_deg: float,
        os_threshold: float = 0.006,
        bc_threshold: float = 0.33,
    ):
        """
        :param distance_threshold_m: Distance threshold [m] used to distinguish
            near and far UEs for overshoot detection.

        :param coverage_threshold_db: SINR threshold [dB] below which a UE is
            considered poorly covered.

        :param overlap_margin_db: Maximum received-power difference [dB] between
            the considered sector and the serving sector for a UE to count toward
            overshoot.

        :param edge_percentile: Distance percentile of a sector's served UEs used
            to define the cell-edge UE subset.

        :param os_threshold: Overshoot-ratio threshold above which overshoot is
            considered excessive.

        :param bc_threshold: Bad-coverage-ratio threshold above which cell-edge
            coverage is considered insufficient.
        """
        self.theta_min_deg = theta_min_deg
        self.theta_max_deg = theta_max_deg
        self.tilt_deg = np.full(num_sectors, float(initial_tilt_deg))
        self.distance_threshold_m = distance_threshold_m
        self.coverage_threshold_db = coverage_threshold_db
        self.overlap_margin_db = overlap_margin_db
        self.edge_percentile = edge_percentile
        self.tilt_step_deg = tilt_step_deg
        self.os_threshold = os_threshold
        self.bc_threshold = bc_threshold

    def initial_select(self) -> np.ndarray:
        """Return initial tilt angles [deg]."""
        return self.tilt_deg

    def update(self, overshoot_per_sector: np.ndarray, per_sector_coverage: np.ndarray,
              has_data: np.ndarray = None) -> np.ndarray:
        """Update tilt angles from externally computed coverage and overshoot.

        :param overshoot_per_sector: [num_sectors] overshoot fractions.
        :param per_sector_coverage: [num_sectors] good-coverage fractions for edge UEs;
            bad coverage is one minus this value.
        :param has_data: optional [num_sectors] bool; False resets that tilt to 0 deg.
        :output: [num_sectors] updated tilt angles.
        """
        logger.function("AdaptiveLegacyTiltController.update start")
        n_os = np.nan_to_num(overshoot_per_sector, nan=0.0)
        r_bc = 1.0 - np.nan_to_num(per_sector_coverage, nan=0.0)

        # Status check
        interference_problem = n_os > self.os_threshold
        coverage_problem = r_bc > self.bc_threshold
        logger.debug("AdaptiveLegacyTiltController.update: interference_problem=%d coverage_problem=%d sectors",
                    int(interference_problem.sum()), int(coverage_problem.sum()))

        # If both problems are present, prioritize the larger normalized severity.
        both_problems = interference_problem & coverage_problem
        os_severity = n_os / self.os_threshold
        bc_severity = r_bc / self.bc_threshold
        tiebreak_downtilt = both_problems & (os_severity >= bc_severity)
        tiebreak_uptilt = both_problems & (os_severity < bc_severity)

        # Increase downtilt for excessive overshoot.
        increase_downtilt = (interference_problem & ~coverage_problem) | tiebreak_downtilt

        # Decrease downtilt for poor coverage.
        decrease_downtilt = (coverage_problem & ~interference_problem) | tiebreak_uptilt

        # Final tilt
        delta_tilt = increase_downtilt * self.tilt_step_deg + decrease_downtilt * (-self.tilt_step_deg)
        if has_data is not None:
            # No data (e.g. a zero-neighbor boundary sector with an undefined overshoot
            # metric) means no decision evidence -- hold the current tilt, the same
            # fallback RLTiltController.decide() uses, instead of forcing an out-of-sweep
            # value that silently overrides theta_min_deg/theta_max_deg for every such
            # sector on every interval.
            delta_tilt = np.where(has_data, delta_tilt, 0.0)
            if not has_data.all():
                logger.warning("AdaptiveLegacyTiltController.update: %d sector(s) with no data, tilt held",
                              int((~has_data).sum()))
        self.tilt_deg = np.clip(self.tilt_deg + delta_tilt, self.theta_min_deg, self.theta_max_deg)
        logger.debug("AdaptiveLegacyTiltController.update: %d sectors changed tilt",
                    int((delta_tilt != 0).sum()))

        logger.function("AdaptiveLegacyTiltController.update end")
        return self.tilt_deg


class RLTiltController(TiltController):
    """Connects the simulation to a generic DRL tilt policy.

    :ivar tilt_idx: [num_sectors] current tilt INDEX -- the action currently in effect.
    """

    def __init__(self, policy, num_sectors: int, initial_tilt_idx: int = 0, variable_size: bool = False):
        """Configure policy bookkeeping.

        :param variable_size: use a list of per-sector 1D observation arrays when
            feature widths differ; otherwise use a dense [num_sectors, num_features]
            array.
        """
        self.policy = policy
        self.variable_size = variable_size
        self.tilt_idx = np.full(num_sectors, initial_tilt_idx, dtype=np.int64)
        self._prev_observations = None
        self._prev_actions = np.zeros(num_sectors, dtype=np.int64)
        self._prev_valid = np.zeros(num_sectors, dtype=bool)

    def initial_select(self) -> np.ndarray:
        """Return initial action-grid indices."""
        return self.tilt_idx

    def learn(self, observations: np.ndarray, rewards: np.ndarray, training: bool,
             has_data: np.ndarray = None, schedule: np.ndarray = None, terminal: bool = False) -> None:
        """Record outcomes for scheduled sectors with valid initial and result states.

        :param observations: result observations, either a dense
            [num_sectors, num_features] array or per-sector arrays in variable_size mode.
        :param rewards: [num_sectors] rewards for the previously cached actions.
        :param training: enable policy learning; False still updates policy history.
        :param has_data: optional [num_sectors] validity mask for result observations.
        :param schedule: optional [num_sectors] bool; False skips transition recording.
        """
        logger.function("RLTiltController.learn start: training=%s terminal=%s", training, terminal)
        num_sectors = len(observations)
        if has_data is None:
            has_data = np.ones(num_sectors, dtype=bool)
        if schedule is None:
            schedule = np.ones(num_sectors, dtype=bool)

        if self._prev_observations is not None and schedule.any():
            transition_valid = schedule & self._prev_valid & has_data
            if transition_valid.any():
                self.policy.observe(self._prev_observations, self._prev_actions, rewards,
                                   observations, terminal, mask=transition_valid, training=training)
                logger.debug("RLTiltController.learn: observed %d valid transitions (training=%s)",
                            int(transition_valid.sum()), training)
        logger.function("RLTiltController.learn end")

    def decide(self, observations: np.ndarray, training: bool,
              has_data: np.ndarray = None, schedule: np.ndarray = None) -> np.ndarray:
        """Select actions and cache decision inputs for the next learn() call.

        :param observations: decision observations, either a dense
            [num_sectors, num_features] array or per-sector arrays in variable_size mode.
        :param has_data: optional validity mask; False holds the previous tilt.
        :param schedule: optional scheduling mask; False preserves tilt and cached state.

        Only scheduled sectors with valid observations select new actions.
        """
        logger.function("RLTiltController.decide start: training=%s", training)
        num_sectors = len(observations)
        if has_data is None:
            has_data = np.ones(num_sectors, dtype=bool)
        if schedule is None:
            schedule = np.ones(num_sectors, dtype=bool)
        logger.debug("RLTiltController.decide: scheduled=%d/%d has_data=%d/%d",
                    int(schedule.sum()), num_sectors, int(has_data.sum()), num_sectors)

        # Masked sectors hold their previous tilt.
        act_mask = schedule & has_data
        actions = self.policy.act(observations, training, mask=act_mask, default_action=self.tilt_idx)

        if self._prev_observations is None:
            self._prev_observations = [None] * num_sectors if self.variable_size else np.zeros_like(observations)

        # Only scheduled sectors' stored state advances this call
        if self.variable_size:
            for i in range(num_sectors):
                if schedule[i]:
                    self._prev_observations[i] = observations[i]
        else:
            self._prev_observations[schedule] = observations[schedule]
        self._prev_actions[schedule] = actions[schedule]
        self._prev_valid[schedule] = has_data[schedule]
        self.tilt_idx[schedule] = actions[schedule]

        logger.function("RLTiltController.decide end")
        return self.tilt_idx

    def update(self, observations: np.ndarray, rewards: np.ndarray, training: bool,
              has_data: np.ndarray = None, schedule: np.ndarray = None,
              terminal: bool = False) -> np.ndarray:
        """Learn the cached action's outcome, then decide the next action from the same observations."""
        self.learn(observations, rewards, training, has_data, schedule, terminal)
        return self.decide(observations, training, has_data, schedule)
