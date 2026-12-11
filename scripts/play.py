"""Share resources between a grid of schools in the terminal, then see what each policy achieved.

Usage:
    python scripts/play.py                               # asks for the schools, resources and policy
    python scripts/play.py --grid-size 7 --resources 120 --policy neediest-first
    python scripts/play.py --display matplotlib --seed 7
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from allocate.baselines import EvenSplitPolicy, NeediestFirstPolicy, RandomPolicy  # noqa: E402
from allocate.env import ResourceAllocationEnv  # noqa: E402
from allocate.evaluation import gini  # noqa: E402

POLICIES = {
    "agent": "the trained PPO agent (25-school grids only)",
    "neediest-first": "hand-written: takes the move that lowers the imbalance most",
    "even-split": "hand-written: sweeps the grid row by row, sharing as it goes",
    "random": "a random move every step",
}
COLOURS = {"below": "\033[30;48;5;222m", "fair": "\033[30;48;5;254m", "above": "\033[97;48;5;25m"}
BOLD, RESET, CLEAR = "\033[1m", "\033[0m", "\033[H\033[2J"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=list(POLICIES))
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "model.zip")
    parser.add_argument("--resources", type=int, help="total resources to share out")
    parser.add_argument("--grid-size", type=int, help="schools per side of the square grid")
    parser.add_argument("--display", choices=["terminal", "matplotlib"], default="terminal")
    parser.add_argument("--seed", type=int, default=None, help="seed for the first starting grid")
    parser.add_argument("--delay", type=float, default=0.15, help="seconds between steps")
    parser.set_defaults(own=None)
    return parser.parse_args()


def ask(question, default, cast=int, valid=lambda value: True):
    while True:
        answer = input(f"{question} [{default}]: ").strip()
        try:
            # Enter keeps the default shown in brackets, read the same way as a typed answer
            value = cast(answer or str(default))
        except ValueError:
            value = None
        if value is not None and valid(value):
            return value
        print("  That isn't a valid answer, try again.")


def fill_in(args, previous=None):
    """Ask for any setting not given as a flag, offering the last run's answers; without a terminal, use defaults."""
    previous = previous or {}
    prompt = sys.stdin.isatty()
    if prompt and args.policy is None:
        print("Policies you can use:")
        for name, about in POLICIES.items():
            print(f"  {name:<15} {about}")
        print()
    if args.grid_size is None:
        question, default = "Schools per side of the grid (5 gives 25 schools)", previous.get("grid_size", 5)
        args.grid_size = ask(question, default, valid=lambda v: 2 <= v <= 12) if prompt else default
    schools = args.grid_size**2
    if args.resources is None and prompt:
        start = ask("Start from a random grid or your own", "random", str, lambda v: v in ("random", "own"))
        if start == "own":
            args.own = ask_grid(args.grid_size)
            args.resources = int(args.own[0].sum())
    if args.resources is None:
        question, default = f"Resources to share between the {schools} schools", 2 * schools
        args.resources = ask(question, default, valid=lambda v: v >= 0) if prompt else default
    if args.policy is None:
        default = previous.get("policy", "agent")
        args.policy = ask("Policy", default, str, lambda v: v in POLICIES) if prompt else default


def whole_numbers(count: int):
    """A parser for `ask`: exactly `count` whole numbers separated by spaces, otherwise None."""

    def parse(text: str) -> Optional[list[int]]:
        words = text.split()
        if len(words) != count:
            return None
        return [int(word) for word in words]

    return parse


def ask_grid(n: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Each row as n whole numbers, then the agent's starting school."""
    print(f"Type how many units each school starts with, {n} numbers per row, separated by spaces.")
    empty_row = " ".join(["0"] * n)
    while True:
        rows = [ask(f"Row {r + 1}", empty_row, whole_numbers(n), lambda v: min(v) >= 0) for r in range(n)]
        grid = np.array(rows, dtype=np.int64)
        if grid.sum() > 0:
            break
        print("  Give at least one school a unit.")

    def inside_grid(position: list[int]) -> bool:
        return 1 <= position[0] <= n and 1 <= position[1] <= n

    row, col = ask("Agent's starting school, row and column", "1 1", whole_numbers(2), inside_grid)
    return grid, (row - 1, col - 1)


def settings(args) -> dict:
    """The step limit grows with the grid: 500 for 25 schools, as in training."""
    return {"grid_size": args.grid_size, "resources": args.resources, "max_steps": 20 * args.grid_size**2}


def agent_available(args) -> bool:
    """The trained agent needs its model file and only knows 5 x 5 grids."""
    return args.model.exists() and args.grid_size == 5


def make_policy(name, args, quiet=False):
    if name == "agent":
        if agent_available(args):
            from allocate.training import load_agent

            return load_agent(args.model)
        if not quiet:
            reason = "only knows 25-school grids" if args.grid_size != 5 else f"isn't at {args.model}"
            print(f"The trained agent {reason}, so the neediest-first rule takes its place.")
            time.sleep(1.5)
            args.policy = "neediest-first"
        name = "neediest-first"
    if name == "neediest-first":
        return NeediestFirstPolicy(args.grid_size, args.resources)
    if name == "even-split":
        return EvenSplitPolicy(args.grid_size, args.resources)
    return RandomPolicy(args.seed)


def describe(grid: np.ndarray) -> dict[str, float]:
    fair = grid.mean()
    low, high = np.floor(fair), np.ceil(fair)
    return {
        "at_fair": int(((grid >= low) & (grid <= high)).sum()),
        "richest": int(grid.max()),
        "empty": int((grid == 0).sum()),
        "gap": int(grid.max() - grid.min()),
        "gini": gini(grid),
    }


def cell(value: int, fair: float, here: bool) -> str:
    if np.floor(fair) <= value <= np.ceil(fair):
        kind = "fair"
    elif value > fair:
        kind = "above"
    else:
        kind = "below"
    text = f"[{value:>3}]" if here else f" {value:>3} "
    return f"{COLOURS[kind]}{BOLD if here else ''}{text}{RESET}"


def draw(env, title: str) -> None:
    grid = env.state
    agent = tuple(env.agent_pos)
    fair = grid.mean()
    now = describe(grid)
    rows = [
        "".join(cell(int(grid[r, c]), fair, (r, c) == agent) for c in range(env.grid_size))
        for r in range(env.grid_size)
    ]
    print(CLEAR + title + "\n")
    print("\n".join(rows))
    print(
        f"\nStep {env.steps}   richest minus poorest {now['gap']} (balanced at 1)   "
        f"schools at their fair share {now['at_fair']} of {grid.size}"
    )
    print(
        f"{COLOURS['below']} below {RESET} {COLOURS['fair']} fair share {RESET} {COLOURS['above']} above {RESET}"
        "   [ ] the agent   Ctrl+C stops the run",
        flush=True,
    )


def run(args, policy, seed, live: bool):
    """Returns the starting grid and position, the end grid, steps taken and whether it balanced."""
    render_mode = "rgb_array" if args.display == "matplotlib" else None
    env = ResourceAllocationEnv(**settings(args), render_mode=render_mode)
    if args.own:
        own_grid, own_pos = args.own
        obs, _ = env.reset(options={"state": own_grid, "agent_pos": own_pos})
    else:
        obs, _ = env.reset(seed=seed)
    start, start_pos = env.state.copy(), tuple(env.agent_pos)
    title = (
        f"{BOLD}Allocate.ai{RESET}  {args.policy} sharing {args.resources} units between "
        f"{env.grid_size**2} schools (fair share {args.resources / env.grid_size**2:.1f} each)"
    )
    image = None
    if live and args.display == "matplotlib":
        import matplotlib.pyplot as plt

        plt.ion()
        _, axis = plt.subplots()
        axis.set_axis_off()
        image = axis.imshow(env.render())
    terminated = truncated = False
    try:
        while not (terminated or truncated):
            if live:
                draw(env, title)
                if image is not None:
                    image.set_data(env.render())
                    plt.pause(0.001)
                time.sleep(args.delay)
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(int(action))
    except KeyboardInterrupt:
        pass
    if live:
        draw(env, title)
    return start, start_pos, env.state.copy(), env.steps, terminated


def replay_all(args, start, start_pos) -> list[tuple[str, int, bool]]:
    """Every policy from the same starting grid, without animation."""
    results = []
    for name in POLICIES:
        if name == args.policy:
            continue
        if name == "agent" and not agent_available(args):
            continue
        policy = make_policy(name, args, quiet=True)
        policy.reset()
        env = ResourceAllocationEnv(**settings(args))
        obs, _ = env.reset(options={"state": start, "agent_pos": start_pos})
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(int(action))
        results.append((name, env.steps, terminated))
    return results


def summary(args, start, end, steps, balanced, others) -> str:
    before, after = describe(start), describe(end)
    head = f"Balanced in {steps} steps." if balanced else f"Not balanced after {steps} steps."
    rows = [
        ("Schools at their fair share", "at_fair", "{:.0f}"),
        ("Units in the richest school", "richest", "{:.0f}"),
        ("Schools with nothing", "empty", "{:.0f}"),
        ("Richest minus poorest", "gap", "{:.0f}"),
        ("Gini (0 = equal)", "gini", "{:.2f}"),
    ]
    lines = [f"\n{BOLD}{head}{RESET}\n", f"{'':<30}{'Start':>8}{'End':>8}"]
    lines += [f"{label:<30}{fmt.format(before[key]):>8}{fmt.format(after[key]):>8}" for label, key, fmt in rows]
    lines.append(f"\n{BOLD}The same starting grid with every policy{RESET}")
    for name, n_steps, ok in sorted(others, key=lambda r: (not r[2], r[1])):
        result = f"balanced in {n_steps} steps" if ok else f"not balanced in {n_steps} steps"
        mark = "  <- this run" if name == args.policy else ""
        lines.append(f"  {name:<15} {result}{mark}")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    seed = args.seed
    while True:
        fill_in(args)
        policy = make_policy(args.policy, args)
        policy.reset()
        start, start_pos, end, steps, balanced = run(args, policy, seed, live=True)
        others = replay_all(args, start, start_pos) + [(args.policy, steps, balanced)]
        print(summary(args, start, end, steps, balanced, others))
        if not sys.stdin.isatty():
            return
        again = "run your grid again" if args.own else "new grid"
        choice = input(f"\nEnter: {again}   s: change settings   q: quit  > ").strip().lower()
        if choice == "q":
            return
        if choice == "s":
            previous = {"grid_size": args.grid_size, "policy": args.policy}
            args.grid_size = args.resources = args.policy = args.own = None
            fill_in(args, previous)
        seed = None


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
