"""Draw the README figures from artifacts/metrics.json and artifacts/evaluation.json.

Usage:
    python scripts/make_figures.py
    python scripts/make_figures.py --artifacts-dir runs/artifacts --figures-dir runs/figures

Writes docs/figures/learning_curves.svg, docs/figures/policy_comparison.svg
and docs/figures/episode.gif, a short animation of the trained agent on one test episode.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from allocate.baselines import EvenSplitPolicy, NeediestFirstPolicy, RandomPolicy  # noqa: E402
from allocate.env import ResourceAllocationEnv  # noqa: E402
from allocate.evaluation import TEST_SEEDS, VALIDATION_SEEDS, evaluate_policy  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "docs" / "figures"

COLOURS = {"dqn": "#257de0", "ppo": "#f47230", "baseline": "#8a8a8a"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DASHES = {"neediest_first": (0, (1, 2)), "even_split": (0, (6, 2, 1, 2)), "random": (0, (4, 3))}
LABELS = {"random": "Random", "even_split": "Even-split sweep", "neediest_first": "Neediest-first",
          "dqn": "DQN", "ppo": "PPO"}


def _style(ax) -> None:
    ax.grid(axis="both", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)


def _save(fig, name: str, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def _mean_min_max(values) -> tuple[float, float, float]:
    values = np.asarray(values)
    return values.mean(), values.min(), values.max()


def learning_curves(metrics: dict, figures_dir: Path = FIGURES) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _style(ax)

    for name, policy in [("neediest_first", NeediestFirstPolicy()), ("even_split", EvenSplitPolicy()),
                         ("random", RandomPolicy(seed=0))]:
        value = evaluate_policy(policy, seeds=VALIDATION_SEEDS)["return_mean"]
        ax.axhline(value, color=COLOURS["baseline"], linewidth=1.2, linestyle=DASHES[name],
                   label=f"{LABELS[name]}: {value:.0f}")

    for algo, info in metrics["algorithms"].items():
        curves = list(info["curves"].values())
        steps = np.array([p["timesteps"] for p in curves[0]])
        values = np.array([[p["return_mean"] for p in c][: len(steps)] for c in curves])
        mean = values.mean(axis=0)
        ax.fill_between(steps, values.min(axis=0), values.max(axis=0), color=COLOURS[algo], alpha=0.15, linewidth=0)
        ax.plot(steps, mean, color=COLOURS[algo], linewidth=2, label=f"{LABELS[algo]} ({len(curves)} seeds)")
        ax.annotate(LABELS[algo], xy=(steps[-1], mean[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)

    ax.set_xlabel("Training steps", color=TEXT, fontsize=10)
    ax.set_ylabel("Mean return, 30 validation episodes", color=TEXT, fontsize=10)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Learning curves (line: mean over seeds, band: min to max)", loc="left", fontsize=11, color=TEXT)
    _save(fig, "learning_curves", figures_dir)


def policy_comparison(metrics: dict, evaluation: dict, figures_dir: Path = FIGURES) -> None:
    # One row per policy: label, colour and (mean, min, max) for each panel.
    # A hand-written policy has one result, so its mean, min and max are the same.
    rows = []
    for name in ("random", "even_split", "neediest_first"):
        s = evaluation["policies"][name]
        panels = [
            (s["return_mean"],) * 3,
            (100 * s["success_rate"],) * 3,
            (s["steps_mean"],) * 3,
        ]
        rows.append((LABELS[name], COLOURS["baseline"], panels))
    for algo, info in metrics["algorithms"].items():
        tests = [r["test"] for r in info["runs"]]
        panels = [
            _mean_min_max([t["return_mean"] for t in tests]),
            _mean_min_max(np.array([t["success_rate"] for t in tests]) * 100),
            _mean_min_max([t["steps_mean"] for t in tests]),
        ]
        rows.append((LABELS[algo], COLOURS[algo], panels))

    panels = ["Mean return (higher is better)", "Episodes balanced, % (higher is better)",
              "Steps per episode (lower is better)"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    y = np.arange(len(rows))[::-1]
    for k, (ax, title) in enumerate(zip(axes, panels)):
        _style(ax)
        ax.grid(axis="y", visible=False)
        for yi, (_, colour, values) in zip(y, rows):
            mean, low, high = values[k]
            ax.barh(yi, mean, height=0.62, color=colour)
            if high > low:
                ax.plot([low, high], [yi, yi], color=TEXT, linewidth=1.2)
            ax.annotate(f"{mean:.0f}" if abs(mean) >= 10 else f"{mean:.1f}", xy=(max(mean, high, 0), yi),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
        ax.axvline(0, color="#bbbbbb", linewidth=0.8)
        ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)
        ax.margins(x=0.18)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=9, color=TEXT)
    first_seed, last_seed = evaluation["test_seeds"]
    episodes = last_seed - first_seed + 1
    fig.suptitle(f"{episodes} test episodes; trained agents: mean over seeds, line = min to max",
                 x=0.01, ha="left", fontsize=9, color=MUTED, y=1.04)
    _save(fig, "policy_comparison", figures_dir)


def episode_gif(policy, seed: int, path: Path, max_frames: int = 80) -> dict:
    """Palette reduced and frames thinned to keep the GIF small."""
    from PIL import Image

    env = ResourceAllocationEnv(render_mode="rgb_array")
    policy.reset()
    obs, _ = env.reset(seed=seed)
    frames = [env.render()]
    done = False
    while not done:
        action, _ = policy.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(int(action))
        frames.append(env.render())
        done = terminated or truncated
    if len(frames) > max_frames:
        # Keep the start and the end; sample the middle evenly
        keep = np.unique(np.linspace(0, len(frames) - 1, max_frames).round().astype(int))
        frames = [frames[i] for i in keep]
    images = [Image.fromarray(f).convert("P", palette=Image.Palette.ADAPTIVE, colors=32) for f in frames]
    durations = [250] * (len(images) - 1) + [2000]
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)
    return {"seed": seed, "steps": info["steps"], "balanced": bool(terminated), "bytes": path.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    figures_dir = args.figures_dir

    metrics = json.loads((args.artifacts_dir / "metrics.json").read_text())
    evaluation = json.loads((args.artifacts_dir / "evaluation.json").read_text())
    learning_curves(metrics, figures_dir)
    policy_comparison(metrics, evaluation, figures_dir)

    from allocate.training import load_agent

    agent = load_agent(args.artifacts_dir / "model.zip", metrics["selected"]["algo"])
    gif = episode_gif(agent, TEST_SEEDS[0], figures_dir / "episode.gif")
    print(f"episode.gif: {gif}")
    print(f"Figures written to {figures_dir}")


if __name__ == "__main__":
    main()
