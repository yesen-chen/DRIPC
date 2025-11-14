import gym
import numpy as np
from dataclasses import dataclass, replace

from copy import deepcopy
from tqdm.auto import trange
from typing import Sequence, Dict, Callable, Tuple, Union


@dataclass(frozen=True)
class Metrics:
    accumulators: Dict[str, Tuple[np.ndarray, np.ndarray]]

    @staticmethod
    def create(metrics: Sequence[str]) -> "Metrics":
        init_metrics = {key: (np.array([0.0]), np.array([0.0])) for key in metrics}
        return Metrics(accumulators=init_metrics)

    def update(self, updates: Dict[str, np.ndarray]) -> "Metrics":
        new_accumulators = deepcopy(self.accumulators)
        for key, value in updates.items():
            acc, steps = new_accumulators[key]
            new_accumulators[key] = (acc + np.asarray(value), steps + 1)

        return replace(self, accumulators=new_accumulators)

    def compute(self) -> Dict[str, np.ndarray]:
        # cumulative_value / total_steps
        return {k: np.array(v[0] / v[1]) for k, v in self.accumulators.items()}


def normalize(arr: np.ndarray, mean: np.ndarray, std: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return (arr - mean) / (std + eps)


def make_env(env_name: str, seed: int) -> gym.Env:
    env = gym.make(env_name)
    env.seed(seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


def wrap_env(
    env: gym.Env,
    state_mean: Union[np.ndarray, float] = 0.0,
    state_std: Union[np.ndarray, float] = 1.0,
    reward_scale: float = 1.0,
) -> gym.Env:
    # PEP 8: E731 do not assign a lambda expression, use a def
    def normalize_state(state):
        return (
            state - state_mean
        ) / state_std  # epsilon should be already added in std.

    def scale_reward(reward):
        # Please be careful, here reward is multiplied by scale!
        return reward_scale * reward

    env = gym.wrappers.TransformObservation(env, normalize_state)
    if reward_scale != 1.0:
        env = gym.wrappers.TransformReward(env, scale_reward)
    return env


def is_goal_reached(reward: float, info: Dict) -> bool:
    if "goal_achieved" in info:
        return info["goal_achieved"]
    return reward > 0  # Assuming that reaching target is a positive reward



def evaluate(env: gym.Env, params, action_fn: Callable, num_episodes: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    env.seed(seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)

    returns = []
    successes = []
    for _ in trange(num_episodes, desc="Eval", leave=False):
    # for _ in range(num_episodes):
        obs, done = env.reset(), False
        goal_achieved = False
        total_reward = 0.0
        while not done:
            action = np.asarray(action_fn(params, obs))
            obs, reward, done, info = env.step(action)
            total_reward += reward
            if not goal_achieved:
                goal_achieved = is_goal_reached(reward, info)
        successes.append(float(goal_achieved))
        returns.append(total_reward)

    return np.array(returns), np.mean(successes)
