"""Train DQN and PPO agents with Stable-Baselines3 and keep the best checkpoint of each run."""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from allocate.env import ResourceAllocationEnv
from allocate.evaluation import TEST_SEEDS, VALIDATION_SEEDS, evaluate_policy
from allocate.wrappers import AgentCentredObservation, CentredPolicy

logger = logging.getLogger(__name__)

ALGORITHMS = ("dqn", "ppo")

# Training episodes stop after 200 steps (evaluation allows 500) so a run sees more
# different starting grids; the neediest-first heuristic needs about 43 steps.
TRAIN_MAX_STEPS = 200

# Chosen with short probe runs on the validation seeds, never on the test seeds.
HYPERPARAMS: dict[str, dict[str, Any]] = {
    "dqn": {
        "learning_rate": 5e-4,
        "buffer_size": 50_000,
        "learning_starts": 2_000,
        "batch_size": 128,
        "gamma": 0.98,
        "train_freq": 4,
        "target_update_interval": 1_000,
        "exploration_fraction": 0.2,
        "exploration_final_eps": 0.05,
        "policy_kwargs": {"net_arch": [128, 64]},
    },
    "ppo": {
        "learning_rate": 3e-4,
        "n_steps": 512,
        "batch_size": 128,
        "n_epochs": 10,
        "gamma": 0.98,
        "ent_coef": 0.01,
        "policy_kwargs": {"net_arch": [128, 64]},
    },
}

# Default training budget per run (CPU, one thread) and the seeds each algorithm is trained with
DEFAULT_TIMESTEPS = {"dqn": 150_000, "ppo": 120_000}
DEFAULT_SEEDS = {"dqn": [0, 1, 2], "ppo": [0, 1, 2, 3, 4]}


def _algorithm_class(algo: str):
    from stable_baselines3 import DQN, PPO

    classes = {"dqn": DQN, "ppo": PPO}
    if algo not in classes:
        raise ValueError(f"algo must be one of {sorted(classes)}")
    return classes[algo]


def build_agent(algo: str, env: ResourceAllocationEnv, seed: int):
    from stable_baselines3.common.monitor import Monitor

    algorithm = _algorithm_class(algo)
    training_env = Monitor(AgentCentredObservation(env))
    return algorithm("MlpPolicy", training_env, seed=seed, verbose=0, device="cpu", **HYPERPARAMS[algo])


def load_agent(path, algo: Optional[str] = None):
    """Without `algo`, reads it from the metrics.json next to the model."""
    path = Path(path)
    if algo is None:
        metrics = path.parent / "metrics.json"
        if not metrics.exists():
            raise ValueError(f"No metrics.json next to {path}; pass algo='dqn' or algo='ppo'")
        algo = json.loads(metrics.read_text())["selected"]["algo"]
    # Schedules are pickled Python functions that may not load on another Python version.
    # They are only needed to continue training, so replace them with constants.
    custom_objects = {
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
    }
    model = _algorithm_class(algo).load(str(path), device="cpu", custom_objects=custom_objects)
    return CentredPolicy(model, name=algo)


def _make_eval_callback(run_dir: Path, eval_freq: int, seeds: list[int]):
    """Every `eval_freq` steps: evaluate on the validation seeds, extend the curve, save the best checkpoint."""
    from stable_baselines3.common.callbacks import BaseCallback

    class ValidationCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.curve: list[dict[str, float]] = []
            self.best = -np.inf

        def evaluate(self) -> None:
            result = evaluate_policy(CentredPolicy(self.model), seeds=seeds)
            point = {
                "timesteps": int(self.num_timesteps),
                "return_mean": result["return_mean"],
                "success_rate": result["success_rate"],
                "steps_mean": result["steps_mean"],
            }
            self.curve.append(point)
            if result["return_mean"] > self.best:
                self.best = result["return_mean"]
                self.model.save(str(run_dir / "best_model.zip"))
            logger.info("%s steps: validation return %.2f, balanced %.0f%%, steps %.0f", point["timesteps"],
                        point["return_mean"], 100 * point["success_rate"], point["steps_mean"])

        def _on_training_start(self) -> None:
            self.evaluate()

        def _on_step(self) -> bool:
            if self.num_timesteps % eval_freq == 0:
                self.evaluate()
            return True

    return ValidationCallback()


def train_run(algo: str, seed: int, timesteps: int, eval_freq: int, runs_dir: Path,
              step_cost: float = 0.0) -> dict[str, Any]:
    """Also writes the summary to runs_dir/<algo>_seed<seed>/summary.json. `step_cost` only shapes training:
    validation and test always use the default reward, so runs with different costs compare fairly."""
    import torch

    torch.set_num_threads(1)
    run_dir = Path(runs_dir) / f"{algo}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    env = ResourceAllocationEnv(max_steps=TRAIN_MAX_STEPS, step_cost=step_cost)
    env.reset(seed=seed)
    model = build_agent(algo, env, seed)
    callback = _make_eval_callback(run_dir, eval_freq, VALIDATION_SEEDS)

    start = time.time()
    model.learn(total_timesteps=timesteps, callback=callback)
    seconds = time.time() - start
    if timesteps % eval_freq != 0:
        # The last steps fell short of a full evaluation interval: score the final model too
        callback.evaluate()

    best_point = max(callback.curve, key=lambda p: p["return_mean"])
    best = load_agent(run_dir / "best_model.zip", algo)
    test = evaluate_policy(best, seeds=TEST_SEEDS)

    summary = {
        "algo": algo,
        "seed": seed,
        "timesteps": timesteps,
        "step_cost": step_cost,
        "train_seconds": round(seconds, 1),
        "best_timesteps": best_point["timesteps"],
        "validation_return": best_point["return_mean"],
        "test": test,
        "curve": callback.curve,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("%s seed %d done in %.0fs: test return %.2f, balanced %.0f%%", algo, seed, seconds,
                test["return_mean"], 100 * test["success_rate"])
    return summary


def _environment_settings() -> dict[str, Any]:
    """Read from a default instance so they cannot drift."""
    env = ResourceAllocationEnv()
    keys = ("grid_size", "resources", "threshold", "max_steps", "reward_mode")
    return {key: getattr(env, key) for key in keys}


def _test_stats(runs: list[dict[str, Any]], key: str) -> dict[str, float]:
    """Mean, std, min and max of one test measure across runs."""
    values = np.array([r["test"][key] for r in runs], dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _algorithm_summary(algo: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Every run of one algorithm: test results across seeds, each run's record and its learning curve."""
    run_records = []
    for r in runs:
        record = {key: r[key] for key in ("seed", "best_timesteps", "validation_return", "train_seconds")}
        record["test"] = r["test"]
        run_records.append(record)

    return {
        "seeds": [r["seed"] for r in runs],
        "timesteps": runs[0]["timesteps"],
        "train_seconds_total": float(sum(r["train_seconds"] for r in runs)),
        "hyperparameters": HYPERPARAMS[algo],
        "test_return": _test_stats(runs, "return_mean"),
        "test_success_rate": _test_stats(runs, "success_rate"),
        "test_steps": _test_stats(runs, "steps_mean"),
        "test_final_gini": _test_stats(runs, "final_gini_mean"),
        "test_final_share_below": _test_stats(runs, "final_share_below_mean"),
        "test_legacy_return": _test_stats(runs, "legacy_return_mean"),
        "runs": run_records,
        "curves": {str(r["seed"]): r["curve"] for r in runs},
    }


def summarise_runs(runs_dir: Path, artifacts_dir: Path) -> dict[str, Any]:
    """Pick the best finished run by validation return; write model.zip and metrics.json to `artifacts_dir`."""
    runs_dir, artifacts_dir = Path(runs_dir), Path(artifacts_dir)
    summaries = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("*/summary.json"))]
    if not summaries:
        raise FileNotFoundError(f"No finished runs in {runs_dir}")

    per_algo: dict[str, Any] = {}
    for algo in ALGORITHMS:
        runs = [s for s in summaries if s["algo"] == algo]
        if runs:
            per_algo[algo] = _algorithm_summary(algo, runs)

    # Model selection uses validation episodes only; test episodes are reported, never used to choose
    chosen = max(summaries, key=lambda s: s["validation_return"])
    chosen_dir = runs_dir / f"{chosen['algo']}_seed{chosen['seed']}"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(chosen_dir / "best_model.zip", artifacts_dir / "model.zip")

    environment = {
        **_environment_settings(),
        "train_max_steps": TRAIN_MAX_STEPS,
        "train_step_cost": chosen.get("step_cost", 0.0),
        "agent_observation": "agent-centred window (allocate/wrappers.py)",
    }
    selected = {
        "algo": chosen["algo"],
        "seed": chosen["seed"],
        "best_timesteps": chosen["best_timesteps"],
        "validation_return": chosen["validation_return"],
        "test": chosen["test"],
    }
    metrics = {
        "environment": environment,
        "validation_seeds": [VALIDATION_SEEDS[0], VALIDATION_SEEDS[-1]],
        "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]],
        "selected": selected,
        "algorithms": per_algo,
    }
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.info("Selected %s seed %d (validation return %.2f) -> %s", chosen["algo"], chosen["seed"],
                chosen["validation_return"], artifacts_dir / "model.zip")
    return metrics
