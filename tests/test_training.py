from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from allocate.env import ResourceAllocationEnv
from allocate.training import export_test_grids
from allocate.wrappers import agent_centred

DOCS_DATA = Path(__file__).resolve().parents[1] / "docs" / "data"


def test_published_test_grids_match_the_environment(tmp_path):
    export_test_grids(tmp_path / "test-grids.json")
    assert (tmp_path / "test-grids.json").read_text() == (DOCS_DATA / "test-grids.json").read_text()


def test_agent_trains_saves_and_loads(tmp_path):
    pytest.importorskip("stable_baselines3")
    from allocate.evaluation import evaluate_policy
    from allocate.training import build_agent, load_agent
    from allocate.wrappers import CentredPolicy

    model = build_agent("dqn", ResourceAllocationEnv(max_steps=50), seed=0)
    model.learn(total_timesteps=300)
    model.save(str(tmp_path / "model.zip"))

    loaded = load_agent(tmp_path / "model.zip", "dqn")
    obs, _ = ResourceAllocationEnv().reset(seed=4)
    assert CentredPolicy(model).predict(obs)[0] == loaded.predict(obs)[0]
    assert np.isfinite(evaluate_policy(loaded, seeds=[1])["return_mean"])


def test_exported_ppo_picks_the_same_actions_as_the_model(tmp_path):
    pytest.importorskip("stable_baselines3")
    from allocate.training import build_agent, export_ppo

    model = build_agent("ppo", ResourceAllocationEnv(), seed=0)
    model.save(str(tmp_path / "model.zip"))
    export_ppo(tmp_path / "model.zip", tmp_path / "ppo-policy.json")
    spec = json.loads((tmp_path / "ppo-policy.json").read_text())

    def array(part):
        return np.frombuffer(base64.b64decode(part["data"]), dtype="<f4").reshape(part["shape"])

    env = ResourceAllocationEnv()
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        # The forward pass of PPOPolicy in docs/allocate.js
        h = agent_centred(obs).ravel()
        for k, layer in enumerate(spec["layers"]):
            h = array(layer["weight"]) @ h + array(layer["bias"])
            if k < len(spec["layers"]) - 1:
                h = np.tanh(h)
        action, _ = model.predict(agent_centred(obs), deterministic=True)
        assert int(np.argmax(h)) == int(action)
