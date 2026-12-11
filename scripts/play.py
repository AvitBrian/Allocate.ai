"""Watch a policy balance resources across the grid of schools.

Usage:
    python scripts/play.py                               # trained agent, terminal display
    python scripts/play.py --policy neediest-first --display matplotlib
    python scripts/play.py --resources 80 --seed 7
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from allocate.baselines import EvenSplitPolicy, NeediestFirstPolicy, RandomPolicy  # noqa: E402
from allocate.env import ACTION_NAMES, ResourceAllocationEnv  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=["agent", "neediest-first", "even-split", "random"], default="agent")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "model.zip")
    parser.add_argument("--resources", type=int, default=50, help="total resources to share out")
    parser.add_argument("--grid-size", type=int, default=5)
    parser.add_argument("--display", choices=["terminal", "matplotlib"], default="terminal")
    parser.add_argument("--seed", type=int, default=None, help="seed for the starting grid")
    parser.add_argument("--delay", type=float, default=0.3, help="seconds between steps")
    return parser.parse_args()


def make_policy(args):
    if args.policy == "agent":
        if args.model.exists() and args.grid_size == 5:
            from allocate.training import load_agent

            return load_agent(args.model)
        print(f"No trained model for this grid at {args.model}; using the neediest-first heuristic instead.")
        args.policy = "neediest-first"
    if args.policy == "neediest-first":
        return NeediestFirstPolicy(args.grid_size, args.resources)
    if args.policy == "even-split":
        return EvenSplitPolicy(args.grid_size, args.resources)
    return RandomPolicy(args.seed)


def main() -> None:
    args = parse_args()
    policy = make_policy(args)
    render_mode = "human" if args.display == "terminal" else "rgb_array"
    env = ResourceAllocationEnv(grid_size=args.grid_size, resources=args.resources, render_mode=render_mode)
    obs, info = env.reset(seed=args.seed)

    image = None
    if args.display == "matplotlib":
        import matplotlib.pyplot as plt

        plt.ion()
        _, ax = plt.subplots()
        ax.set_axis_off()
        image = ax.imshow(env.render())

    total_reward, done = 0.0, False
    while not done:
        time.sleep(args.delay)
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        total_reward += reward
        done = terminated or truncated
        if image is not None:
            image.set_data(env.render())
            plt.pause(0.001)
        print(f"Action taken: {ACTION_NAMES[int(action)]}   reward {reward:+.1f}   total {total_reward:.1f}")

    outcome = "balanced in" if terminated else "not balanced after"
    print(f"\nSimulation complete: {outcome} {info['steps']} steps, total reward {total_reward:.1f}.")
    env.close()


if __name__ == "__main__":
    main()
