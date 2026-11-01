"""Optional per-sector decision logging for the DRL training loop.

Each row records a pre-decision state, action, immediate reward, and
post-decision state, plus available policy and oracle diagnostics.
async_order records decision order within the interval. Analyze outputs
with scripts/drl_diagnostics_report.py.
"""

import json
from pathlib import Path

import numpy as np

from helpers.utils import get_logger

logger = get_logger(__name__)


class DrlDiagnosticsLogger:
    """Buffer per-decision rows in memory until flush() writes them to disk."""

    def __init__(self, num_bs: int, downtilt_sweep_deg, policy_name: str, feature_names):
        self.num_bs = num_bs
        self.downtilt_sweep_deg = np.asarray(downtilt_sweep_deg, dtype=float)
        self.policy_name = policy_name
        self.feature_names = list(feature_names)
        self.rows = []
        self._interval = -1
        self._decision_counter = 0

    def start_interval(self, interval: int) -> None:
        """Reset the decision-order counter at the start of an interval."""
        self._interval = interval
        self._decision_counter = 0

    def log_decision(self, sector: int, training: bool, state: np.ndarray,
                     tilt_before_deg: float, action_before_idx: int,
                     action_idx: int, tilt_after_deg: float,
                     reward, has_data: bool,
                     next_state=None,
                     decision_info: dict = None,
                     oracle_action_idx: int = None, oracle_coverage_per_candidate=None,
                     td_losses=None) -> None:
        """Record one sector's decision and its immediate outcome.

        :param state, next_state: [num_features] pre/post-decision observations;
            next_state may be None when has_data is False.
        :param tilt_before_deg, tilt_after_deg: pre/post-decision tilt [deg].
        :param action_before_idx, action_idx: corresponding action-grid indices.
        :param reward, has_data: post-decision reward and transition validity.
        :param decision_info: optional {epsilon, exploratory, q_values} diagnostics.
        :param oracle_action_idx: best counterfactual action at the pre-decision
            tilt vector, or None when disabled.
        :param oracle_coverage_per_candidate: [num_tilts] network coverage with only
            this sector's tilt varied.
        :param td_losses: optional losses from this sector's training steps this turn.
        """
        row = {
            "interval": self._interval,
            "sector": int(sector),
            "async_order": self._decision_counter,
            "training": bool(training),
            "has_data": bool(has_data),
            "state": json.dumps(np.asarray(state, dtype=float).round(6).tolist()),
            "next_state": (json.dumps(np.asarray(next_state, dtype=float).round(6).tolist())
                          if next_state is not None else None),
            "reward": (float(reward) if reward is not None and np.isfinite(reward) else None),
            "tilt_before_deg": float(tilt_before_deg),
            "action_before_idx": int(action_before_idx),
            "action_idx": int(action_idx),
            "tilt_after_deg": float(tilt_after_deg),
        }

        decision_info = decision_info or {}
        epsilon = decision_info.get("epsilon")
        exploratory = decision_info.get("exploratory")
        q_values = decision_info.get("q_values")
        row["epsilon"] = float(epsilon) if epsilon is not None else None
        row["exploratory"] = bool(exploratory) if exploratory is not None else None
        if q_values is not None:
            q_arr = np.asarray(q_values, dtype=float)
            q_sorted = np.sort(q_arr)[::-1]
            row["q_values"] = json.dumps(q_arr.round(6).tolist())
            row["q_max"] = float(q_sorted[0])
            row["q_gap"] = float(q_sorted[0] - q_sorted[1]) if len(q_sorted) > 1 else None
            row["greedy_action_idx"] = int(np.argmax(q_arr))
        else:
            row["q_values"] = None
            row["q_max"] = None
            row["q_gap"] = None
            row["greedy_action_idx"] = None

        if oracle_action_idx is not None:
            oc = np.asarray(oracle_coverage_per_candidate, dtype=float)
            row["oracle_action_idx"] = int(oracle_action_idx)
            row["mismatch"] = bool(oracle_action_idx != action_idx)
            row["action_distance"] = int(abs(oracle_action_idx - action_idx))
            row["oracle_coverage"] = float(oc[oracle_action_idx])
            row["dqn_coverage"] = float(oc[action_idx])
            row["oracle_regret"] = row["oracle_coverage"] - row["dqn_coverage"]
        else:
            row["oracle_action_idx"] = None
            row["mismatch"] = None
            row["action_distance"] = None
            row["oracle_coverage"] = None
            row["dqn_coverage"] = None
            row["oracle_regret"] = None

        if td_losses:
            row["td_loss_mean"] = float(np.mean(td_losses))
            row["td_loss_count"] = len(td_losses)
        else:
            row["td_loss_mean"] = None
            row["td_loss_count"] = 0

        self.rows.append(row)
        self._decision_counter += 1

    def flush(self, out_dir) -> None:
        """Write the feature map and buffered rows to Parquet, with CSV fallback.

        Empty logs are supported.
        """
        import pandas as pd

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        (out_dir / "state_feature_map.json").write_text(json.dumps({
            "feature_names": self.feature_names,
            "policy_name": self.policy_name,
            "downtilt_sweep_deg": self.downtilt_sweep_deg.tolist(),
            "num_bs": self.num_bs,
        }, indent=2))

        df = pd.DataFrame(self.rows)
        try:
            import pyarrow  # noqa: F401 -- presence check only
            df.to_parquet(out_dir / "experience_log.parquet", index=False)
            logger.info("DrlDiagnosticsLogger.flush: wrote %d rows to %s/experience_log.parquet",
                       len(df), out_dir)
        except ImportError:
            df.to_csv(out_dir / "experience_log.csv", index=False)
            logger.info("DrlDiagnosticsLogger.flush: pyarrow not installed, wrote %d rows to "
                       "%s/experience_log.csv", len(df), out_dir)
