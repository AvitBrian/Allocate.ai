from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import allocate  # noqa: F401  (registers the environment id)
from allocate.env import DOWN, LEFT, REDISTRIBUTE, UP, ResourceAllocationEnv


def test_passes_gymnasium_env_checker():
    check_env(ResourceAllocationEnv(), skip_render_check=True)
    check_env(gym.make("allocate/ResourceAllocation-v0", render_mode="rgb_array").unwrapped)


def test_reset_and_step_follow_the_gymnasium_api():
    env = ResourceAllocationEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (2, 5, 5) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert set(info) >= {"steps", "imbalance", "std", "balanced"}

    result = env.step(REDISTRIBUTE)
    assert len(result) == 5
    obs, reward, terminated, truncated, info = result
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float) and isinstance(terminated, bool) and isinstance(truncated, bool)


def test_observation_shows_agent_position():
    env = ResourceAllocationEnv()
    obs, _ = env.reset(seed=1, options={"agent_pos": (3, 1)})
    assert obs[1].sum() == 1 and obs[1, 3, 1] == 1


def test_resources_are_conserved():
    env = ResourceAllocationEnv(resources=73)
    env.reset(seed=2)
    assert env.state.sum() == 73
    rng = np.random.default_rng(0)
    for _ in range(200):
        env.step(int(rng.integers(5)))
        assert env.state.sum() == 73
        assert env.state.min() >= 0


def test_same_seed_gives_same_episode():
    def trajectory(seed):
        env = ResourceAllocationEnv()
        obs, _ = env.reset(seed=seed)
        frames = [obs]
        for action in [0, 1, 2, 3, 4] * 10:
            obs, *_ = env.step(action)
            frames.append(obs)
        return np.stack(frames)

    np.testing.assert_array_equal(trajectory(5), trajectory(5))
    assert not np.array_equal(trajectory(5), trajectory(6))


def test_reward_is_minus_the_share_of_misplaced_resources():
    env = ResourceAllocationEnv(grid_size=3, resources=9)
    state = np.array([[9, 0, 0], [0, 0, 0], [0, 0, 0]])
    env.reset(seed=0, options={"state": state, "agent_pos": (0, 0)})
    # Splitting 9 units between (0,0), (1,0) and (0,1) gives 3 each. The fair share
    # is 1, so 6 of the 9 units are still in the wrong school (imbalance 8 -> 6)
    _, reward, terminated, _, info = env.step(REDISTRIBUTE)
    assert not terminated
    assert info["imbalance"] == pytest.approx(6.0)
    assert reward == pytest.approx(-6.0 / 9)


def test_step_cost_is_charged_on_every_step():
    state = np.array([[9, 0, 0], [0, 0, 0], [0, 0, 0]])
    plain = ResourceAllocationEnv(grid_size=3, resources=9)
    charged = ResourceAllocationEnv(grid_size=3, resources=9, step_cost=0.05)
    for env in (plain, charged):
        env.reset(seed=0, options={"state": state, "agent_pos": (0, 0)})
    assert charged.step(REDISTRIBUTE)[1] == pytest.approx(plain.step(REDISTRIBUTE)[1] - 0.05)
    with pytest.raises(ValueError):
        ResourceAllocationEnv(step_cost=-1)


def test_bumping_into_the_edge_changes_nothing_and_still_costs():
    env = ResourceAllocationEnv()
    env.reset(seed=0, options={"agent_pos": (0, 0)})
    before = env.state.copy()
    imbalance = env._imbalance()
    _, reward, _, _, _ = env.step(UP)
    np.testing.assert_array_equal(env.state, before)
    assert reward == pytest.approx(-imbalance / 50)
    _, reward_again, _, _, _ = env.step(LEFT)
    assert reward_again == reward < 0


def test_balancing_ends_the_episode_at_zero_cost():
    env = ResourceAllocationEnv(grid_size=2, resources=8)
    env.reset(seed=0, options={"state": [[4, 2], [2, 0]], "agent_pos": (0, 0)})
    _, reward, terminated, truncated, info = env.step(DOWN)
    # (1,0) with neighbours (0,0) and (1,1): 2+4+0 = 6 -> 2 each, grid all 2s
    assert terminated and not truncated and info["balanced"]
    assert reward == 0.0


def test_faster_balancing_earns_more():
    from allocate.baselines import NeediestFirstPolicy, RandomPolicy
    from allocate.evaluation import run_episode

    env = ResourceAllocationEnv()
    heuristic = run_episode(env, NeediestFirstPolicy(), seed=21)
    random = run_episode(env, RandomPolicy(seed=0), seed=21)
    assert heuristic["steps"] < random["steps"]
    assert heuristic["return"] > random["return"]


def test_episode_is_truncated_at_max_steps():
    env = ResourceAllocationEnv(max_steps=3)
    env.reset(seed=0, options={"agent_pos": (0, 0)})
    results = [env.step(UP) for _ in range(3)]
    assert [r[3] for r in results] == [False, False, True]


def test_legacy_reward_pays_for_any_redistribution():
    env = ResourceAllocationEnv(reward_mode="legacy")
    env.reset(seed=0, options={"agent_pos": (0, 0)})
    _, reward, _, _, info = env.step(UP)
    assert reward == 0.0 and not info["redistributed"]
    _, reward, _, _, info = env.step(REDISTRIBUTE)
    assert reward == 1.0 and info["redistributed"]


def test_render_modes():
    env = ResourceAllocationEnv(render_mode="ansi")
    env.reset(seed=0, options={"agent_pos": (0, 0)})
    text = env.render()
    assert text.count("[") == 1 and len(text.splitlines()) == 5

    env = ResourceAllocationEnv(render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        ResourceAllocationEnv(reward_mode="other")
    env = ResourceAllocationEnv()
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(7)


def test_small_resource_totals_reset_without_error():
    for resources in (0, 1, 3):
        env = ResourceAllocationEnv(resources=resources)
        obs, _ = env.reset(seed=0)
        assert env.state.sum() == resources
        assert env.observation_space.contains(obs)


def test_agent_centred_view_puts_the_agent_in_the_middle():
    from allocate.wrappers import AgentCentredObservation, agent_centred

    env = ResourceAllocationEnv()
    obs, _ = env.reset(seed=0, options={"agent_pos": (0, 4)})
    view = agent_centred(obs)
    assert view.shape == (2, 9, 9)
    # Centre of the window is the agent's own school; the grid sits below and to the left
    assert view[0, 4, 4] == obs[0, 0, 4]
    assert view[0, 5, 3] == obs[0, 1, 3]
    assert view[1].sum() == 25 and view[1, 3, 4] == 0
    check_env(AgentCentredObservation(ResourceAllocationEnv()), skip_render_check=True)


def test_split_evenly_and_imbalance_helpers():
    from allocate.env import imbalance, split_evenly

    grid = np.array([[9, 0, 0], [0, 0, 0], [0, 0, 0]])
    out = split_evenly(grid, (0, 0))
    np.testing.assert_array_equal(out, [[3, 3, 0], [3, 0, 0], [0, 0, 0]])
    assert grid[0, 0] == 9  # the input grid is not changed
    # Remainder stays with the school at the given position first
    np.testing.assert_array_equal(split_evenly(np.array([[2, 0], [0, 0]]), (1, 1)), [[2, 0], [0, 0]])
    np.testing.assert_array_equal(split_evenly(np.array([[0, 2], [2, 0]]), (0, 0)), [[2, 1], [1, 0]])
    assert imbalance(grid) == 8.0 and imbalance(out) == 6.0

