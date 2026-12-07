from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from allocate.env import ResourceAllocationEnv  # noqa: E402
from allocate.evaluation import evaluate_policy  # noqa: E402
from allocate.training import build_agent, load_agent  # noqa: E402
from allocate.wrappers import CentredPolicy  # noqa: E402


def test_agent_trains_saves_and_loads(tmp_path):
    torch.set_num_threads(1)
    model = build_agent("dqn", ResourceAllocationEnv(max_steps=50), seed=0)
    model.learn(total_timesteps=300)
    path = tmp_path / "model.zip"
    model.save(str(path))

    loaded = load_agent(path, "dqn")
    obs, _ = ResourceAllocationEnv().reset(seed=4)
    assert CentredPolicy(model).predict(obs)[0] == loaded.predict(obs)[0]

    summary = evaluate_policy(loaded, seeds=[1, 2], make_env=lambda: ResourceAllocationEnv(max_steps=20))
    assert summary["episodes"] == 2 and np.isfinite(summary["return_mean"])


def test_unknown_algorithm_is_rejected():
    with pytest.raises(ValueError):
        build_agent("a2c", ResourceAllocationEnv(), seed=0)


def test_committed_model_still_balances_the_first_test_grids():
    from pathlib import Path

    from allocate.evaluation import TEST_SEEDS

    model_path = Path(__file__).resolve().parents[1] / "artifacts" / "model.zip"
    if not model_path.exists():
        pytest.skip("no committed model")
    torch.set_num_threads(1)
    agent = load_agent(model_path)
    summary = evaluate_policy(agent, seeds=TEST_SEEDS[:20])
    # artifacts/evaluation.json: the selected model balances 96.5% of all 200 test grids
    assert summary["success_rate"] >= 0.9


def test_load_agent_needs_an_algorithm_without_metrics(tmp_path):
    model = build_agent("dqn", ResourceAllocationEnv(max_steps=20), seed=0)
    model.save(str(tmp_path / "model.zip"))
    with pytest.raises(ValueError):
        load_agent(tmp_path / "model.zip")

