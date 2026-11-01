"""Construct policies lazily; import PyTorch only for DQN or PPO."""

from helpers.utils import get_logger

logger = get_logger(__name__)


def create_policy(name, num_sectors, num_features, num_actions, action_grid_deg=None,
                  dqn_kwargs=None, ppo_kwargs=None, algorithm_seed=0, device=None, expose_diagnostics=False):
    """Construct a random, DQN, or PPO policy.

    :param name: "random", "dqn", or "ppo".
    :param action_grid_deg: [num_actions] tilt values [deg]; required for PPO.
    :param dqn_kwargs, ppo_kwargs: hyperparameters for the selected policy.
    :param device: PyTorch device; defaults to CUDA when available.
    :param expose_diagnostics: enable optional policy diagnostics; ignored by
        RandomPolicy.
    """
    logger.function("create_policy start: name=%s num_sectors=%d num_features=%s num_actions=%d",
                    name, num_sectors, num_features, num_actions)

    if name == "random":
        from drl.random_policy import RandomPolicy
        logger.info("create_policy: selected policy=random")
        policy = RandomPolicy(num_sectors, num_actions, algorithm_seed=algorithm_seed)
        logger.function("create_policy end: name=random")
        return policy

    if name == "dqn":
        import torch
        from drl.dqn import Dqn
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        logger.info("create_policy: selected policy=dqn model=%s device=%s",
                   (dqn_kwargs or {}).get("model", "wesn"), device)
        policy = Dqn(num_sectors, num_features, num_actions,
                    algorithm_seed=algorithm_seed, device=device,
                    expose_diagnostics=expose_diagnostics,
                    **(dqn_kwargs or {}))
        logger.function("create_policy end: name=dqn")
        return policy

    if name == "ppo":
        import torch
        from drl.ppo import Ppo
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if action_grid_deg is None:
            raise ValueError("create_policy: action_grid_deg is required for policy=ppo")
        logger.info("create_policy: selected policy=ppo device=%s", device)
        policy = Ppo(num_sectors, num_features, action_grid_deg,
                    algorithm_seed=algorithm_seed, device=device,
                    expose_diagnostics=expose_diagnostics,
                    **(ppo_kwargs or {}))
        logger.function("create_policy end: name=ppo")
        return policy

    logger.warning("create_policy: unknown policy name=%s", name)
    raise ValueError(f"Unknown policy: {name!r}")
