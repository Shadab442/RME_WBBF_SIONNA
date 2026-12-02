"""CartPole-v1 sanity check for our OWN PPO machinery (drl/ppo.py, algorithm/wesn.py),
mirroring test_cartpole_wesn_dqn.py: a standard benchmark, independent of the tilt-control pipeline.

CartPole is a single agent, so Ppo is used with num_sectors=1 and its per-sector array interface
intact. The two actions (push left/right) are the "tilt grid" [0, 1] of the categorical policy, so
the sampled grid index is the environment action. With one sector, critic_mode "neighborhood" and
"full" both see just that sector's state (neighbor_ids has no neighbors); they still exercise the
separate, slower critic update.

Run: python scripts/tests/test_cartpole_wesn_ppo.py [mlp|wesn|rnn] [independent|neighborhood|full]
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import gymnasium as gym

from drl.factory import create_policy
from helpers.utils import LiveMetricsPlot, RepoLogging, get_logger

RepoLogging.configure("INFO")
logger = get_logger(__name__)

MODEL = sys.argv[1] if len(sys.argv) > 1 else "wesn"
CRITIC_MODE = sys.argv[2] if len(sys.argv) > 2 else "independent"
NUM_EPISODES = 1000
ALGORITHM_SEED = 1
SOLVED_REWARD = 195.0  # classic CartPole "solved" bar, mean over the last 100 episodes
MOVING_AVERAGE_WINDOW = 20

# Fixed per-feature normalization, same as the DQN test.
OBS_SCALE = np.array([2.4, 3.0, 0.2095, 3.5], dtype=np.float32)


def normalize_obs(obs):
    return np.clip(obs / OBS_SCALE, -1.0, 1.0)


OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "cartpole_ppo_sanity",
                       f"{MODEL}_{CRITIC_MODE}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    env = gym.make("CartPole-v1")
    num_features = env.observation_space.shape[0]  # 4: cart pos/vel, pole angle/angular vel
    num_actions = env.action_space.n  # 2: push left/right

    ppo_kwargs = dict(
        model=MODEL,
        hidden_sizes=(64,),
        wesn=dict(units=512, connectivity=0.5, spectral_radius=0.8, leaky=1.0, win_len=16),
        rnn=dict(units=64, win_len=16),
        learning_rate=3e-4,
        gamma=0.99,
        episodic=True,  # CartPole has real terminal states, unlike tilt control.
        gae_lambda=0.95,
        clip_epsilon=0.2,
        entropy_coef=0.01,
        rollout_length=128,
        epochs_per_update=4,
        minibatch_size=32,
        action_dist="categorical",
        critic_mode=CRITIC_MODE,
        critic_update_every=2,  # intervals; num_sectors=1, so every 2 recorded transitions
        neighbor_ids=np.full((1, 1), -1, dtype=int),
    )
    logger.info("CartPole PPO sanity check: model=%s critic_mode=%s num_features=%d num_actions=%d episodes=%d",
               MODEL, CRITIC_MODE, num_features, num_actions, NUM_EPISODES)
    policy = create_policy("ppo", 1, num_features, num_actions,
                           action_grid_deg=np.arange(num_actions, dtype=float),
                           ppo_kwargs=ppo_kwargs, algorithm_seed=ALGORITHM_SEED, device="cpu")

    plot = LiveMetricsPlot(OUT_DIR, xlabel="episode", moving_average_window=MOVING_AVERAGE_WINDOW)

    episode_rewards = []
    for episode in range(NUM_EPISODES):
        obs, _ = env.reset(seed=ALGORITHM_SEED + episode)
        obs = normalize_obs(np.asarray(obs, dtype=np.float32))[None, :]
        done = False
        total_reward = 0.0
        losses_before = len(policy.step_losses)

        while not done:
            action = policy.act(obs, training=True)
            next_obs, reward, terminated, truncated, _ = env.step(int(action[0]))
            next_obs = normalize_obs(np.asarray(next_obs, dtype=np.float32))[None, :]
            # terminal=terminated (not truncated): a time-limit cutoff isn't a real terminal state.
            policy.observe(obs, action, np.array([reward]), next_obs, terminal=terminated)
            obs = next_obs
            total_reward += reward
            done = terminated or truncated

        policy.end_episode()
        episode_rewards.append(total_reward)
        loss = float(np.mean(policy.step_losses[losses_before:])) if len(policy.step_losses) > losses_before else np.nan
        plot.update(episode, np.array([total_reward]), loss)

        if episode % 10 == 0:
            recent_mean = np.mean(episode_rewards[-20:])
            logger.info("episode %3d: reward=%.1f recent20_mean=%.1f", episode, total_reward, recent_mean)

    plot.close()
    env.close()

    final_mean = float(np.mean(episode_rewards[-100:]))
    solved = final_mean >= SOLVED_REWARD
    logger.info("FINAL: mean reward over last 100 episodes=%.1f solved=%s", final_mean, solved)
    print(f"FINAL: model={MODEL} critic_mode={CRITIC_MODE} mean_reward_last100={final_mean:.1f} solved={solved}")


if __name__ == "__main__":
    main()
