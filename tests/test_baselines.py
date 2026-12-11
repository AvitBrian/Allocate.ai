from __future__ import annotations

import numpy as np
import pytest

from allocate.baselines import EvenSplitPolicy, NeediestFirstPolicy, RandomPolicy
from allocate.env import ResourceAllocationEnv
from allocate.evaluation import evaluate_policy, gini, grid_outcome, run_episode

SEEDS = [11, 12, 13, 14, 15]


@pytest.mark.parametrize(
    "policy", [RandomPolicy(seed=0), EvenSplitPolicy(), NeediestFirstPolicy()], ids=lambda p: p.name
)
def test_baselines_return_valid_actions(policy):
    env = ResourceAllocationEnv()
    obs, _ = env.reset(seed=0)
    for _ in range(50):
        action, _ = policy.predict(obs)
        assert env.action_space.contains(action)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break


@pytest.mark.parametrize("policy", [EvenSplitPolicy(), NeediestFirstPolicy()], ids=lambda p: p.name)
def test_heuristics_balance_the_grid(policy):
    summary = evaluate_policy(policy, seeds=SEEDS)
    assert summary["success_rate"] == 1.0
    assert summary["final_gini_mean"] == 0.0


def test_neediest_first_is_faster_than_random():
    heuristic = evaluate_policy(NeediestFirstPolicy(), seeds=SEEDS)
    random = evaluate_policy(RandomPolicy(seed=0), seeds=SEEDS)
    assert heuristic["steps_mean"] < random["steps_mean"]
    assert heuristic["return_mean"] > random["return_mean"]


def test_evaluation_is_reproducible():
    first = evaluate_policy(RandomPolicy(seed=3), seeds=SEEDS, keep_episodes=True)
    second = evaluate_policy(RandomPolicy(seed=3), seeds=SEEDS, keep_episodes=True)
    assert first == second


def test_episode_record_has_outcome_measures():
    record = run_episode(ResourceAllocationEnv(), NeediestFirstPolicy(), seed=11)
    assert record["balanced"] and record["final_imbalance"] == 0.0
    assert record["start_gini"] > 0.5


def test_gini_and_grid_outcome():
    assert gini(np.full(25, 2)) == 0.0
    one_school = np.zeros(25)
    one_school[0] = 50
    assert gini(one_school) == pytest.approx(24 / 25)
    outcome = grid_outcome(np.array([[4, 0], [2, 2]]))
    assert outcome["share_below"] == 0.25 and outcome["imbalance"] == 2.0
