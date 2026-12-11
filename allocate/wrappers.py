"""Agent-centred view of the grid, used as the input of the trained agents."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


def agent_centred(obs: np.ndarray) -> np.ndarray:
    """
    Centre the agent in a (2n-1) x (2n-1) window; channel 1 marks cells inside the grid. An input cell
    then always means "the school above me" etc., which is what an action's effect depends on.
    """
    obs = np.asarray(obs, dtype=np.float32)
    n = obs.shape[-1]
    x, y = np.argwhere(obs[1] > 0.5)[0]
    window = np.zeros((2, 2 * n - 1, 2 * n - 1), dtype=np.float32)
    top, left = n - 1 - x, n - 1 - y
    window[0, top : top + n, left : left + n] = obs[0]
    window[1, top : top + n, left : left + n] = 1.0
    return window


class AgentCentredObservation(gym.ObservationWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        n = env.observation_space.shape[-1]
        high = float(env.observation_space.high.max())
        self.observation_space = spaces.Box(low=0.0, high=high, shape=(2, 2 * n - 1, 2 * n - 1), dtype=np.float32)

    def observation(self, observation):
        return agent_centred(observation)


class CentredPolicy:
    """Lets a trained model take the environment's own observation, like the baselines do."""

    def __init__(self, model, name: str = "agent"):
        self.model = model
        self.name = name

    def reset(self) -> None:
        """Nothing to reset between episodes."""

    def predict(self, obs, deterministic: bool = True):
        action, state = self.model.predict(agent_centred(obs), deterministic=deterministic)
        return int(action), state
