from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

from allocate.env import ResourceAllocationEnv, imbalance

# Seed ranges. Training uses the run seed, model selection uses VALIDATION_SEEDS and
# every number in the README uses TEST_SEEDS, so the reported episodes were never
# used to pick a model.
VALIDATION_SEEDS = list(range(50_000, 50_030))
TEST_SEEDS = list(range(100_000, 100_200))


def gini(values: np.ndarray) -> float:
    """0 = perfectly equal, 1 = one school has everything."""
    x = np.sort(np.asarray(values, dtype=np.float64).ravel())
    n = x.size
    index = np.arange(1, n + 1)
    return float((2 * index - n - 1).dot(x) / (n * x.sum()))


def grid_outcome(state: np.ndarray) -> dict[str, float]:
    fair_share = state.mean()
    return {
        "std": float(state.std()),
        "gini": gini(state),
        "share_below": float((state < np.floor(fair_share)).mean()),
        "imbalance": imbalance(state),
    }


def rollout(env: ResourceAllocationEnv, policy, obs: np.ndarray) -> Iterator[tuple[float, dict[str, Any]]]:
    """Let `policy` act from `obs` until the episode ends, yielding each step's reward and info."""
    policy.reset()
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        yield reward, info


def run_episode(env: ResourceAllocationEnv, policy, seed: int) -> dict[str, Any]:
    """Also counts redistributions, the return under the "per_redistribution" reward, to compare how it ranks
    the same behaviour."""
    obs, _ = env.reset(seed=seed)
    start = grid_outcome(env.state)
    total_reward, redistributions = 0.0, 0
    for reward, info in rollout(env, policy, obs):
        total_reward += reward
        redistributions += info["redistributed"]
    end = grid_outcome(env.state)
    return {
        "seed": seed,
        "return": total_reward,
        "redistributions": redistributions,
        "steps": info["steps"],
        "balanced": info["balanced"],
        "start_gini": start["gini"],
        "start_imbalance": start["imbalance"],
        **{f"final_{k}": v for k, v in end.items()},
    }


def summarise(episodes: list[dict[str, Any]]) -> dict[str, float]:
    def column(key):
        return np.array([e[key] for e in episodes], dtype=np.float64)

    balanced = column("balanced").astype(bool)
    steps = column("steps")
    steps_to_balance_median = float(np.median(steps[balanced])) if balanced.any() else None
    return {
        "episodes": len(episodes),
        "return_mean": float(column("return").mean()),
        "return_std": float(column("return").std()),
        "redistributions_mean": float(column("redistributions").mean()),
        "success_rate": float(balanced.mean()),
        "steps_mean": float(steps.mean()),
        "steps_to_balance_median": steps_to_balance_median,
        "start_gini_mean": float(column("start_gini").mean()),
        "final_gini_mean": float(column("final_gini").mean()),
        "final_std_mean": float(column("final_std").mean()),
        "final_share_below_mean": float(column("final_share_below").mean()),
        "final_imbalance_mean": float(column("final_imbalance").mean()),
    }


def evaluate_policy(policy, seeds: Iterable[int] = TEST_SEEDS) -> dict[str, Any]:
    env = ResourceAllocationEnv()
    episodes = [run_episode(env, policy, seed) for seed in seeds]
    env.close()
    return summarise(episodes)
