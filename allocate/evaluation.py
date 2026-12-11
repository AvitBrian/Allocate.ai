"""Run policies on fixed seeds and summarise the outcome in interpretable numbers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Callable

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
    total = x.sum()
    if total == 0:
        return 0.0
    n = x.size
    index = np.arange(1, n + 1)
    return float((2 * index - n - 1).dot(x) / (n * total))


def grid_outcome(state: np.ndarray) -> dict[str, float]:
    """share_below: share of schools holding less than the fair share rounded down."""
    fair_share = state.mean()
    return {
        "std": float(state.std()),
        "gini": gini(state),
        "share_below": float((state < np.floor(fair_share)).mean()),
        "imbalance": imbalance(state),
    }


def run_episode(env: ResourceAllocationEnv, policy, seed: int) -> dict[str, Any]:
    """Also tallies the legacy reward over the same trajectory, to show how it ranks the same behaviour."""
    policy.reset()
    obs, _ = env.reset(seed=seed)
    start = grid_outcome(env.state)
    total_reward, legacy_reward, steps = 0.0, 0.0, 0
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        total_reward += reward
        # Legacy reward: +1 whenever the action redistributed (anything except bumping into the edge)
        legacy_reward += 1.0 if info["redistributed"] else 0.0
        steps += 1
    end = grid_outcome(env.state)
    return {
        "seed": seed,
        "return": total_reward,
        "legacy_return": legacy_reward,
        "steps": steps,
        "balanced": bool(terminated),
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
        "legacy_return_mean": float(column("legacy_return").mean()),
        "success_rate": float(balanced.mean()),
        "steps_mean": float(steps.mean()),
        "steps_to_balance_median": steps_to_balance_median,
        "start_gini_mean": float(column("start_gini").mean()),
        "final_gini_mean": float(column("final_gini").mean()),
        "final_std_mean": float(column("final_std").mean()),
        "final_share_below_mean": float(column("final_share_below").mean()),
        "final_imbalance_mean": float(column("final_imbalance").mean()),
    }


def evaluate_policy(
    policy,
    seeds: Iterable[int] = TEST_SEEDS,
    make_env: Callable[[], ResourceAllocationEnv] = ResourceAllocationEnv,
    keep_episodes: bool = False,
) -> dict[str, Any]:
    env = make_env()
    episodes = [run_episode(env, policy, seed) for seed in seeds]
    env.close()
    result: dict[str, Any] = summarise(episodes)
    if keep_episodes:
        result["per_episode"] = episodes
    return result
