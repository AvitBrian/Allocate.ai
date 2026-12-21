"""Compare the trained agent with simple policies on the same fixed test episodes.

Usage:
    python scripts/evaluate.py                       # 200 test episodes, writes artifacts/evaluation.json
    python scripts/evaluate.py --episodes 50 --model artifacts/model.zip
    python scripts/evaluate.py --episodes 20 --min-success 0.9 --output /tmp/check.json   # CI check
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from allocate.baselines import EvenSplitPolicy, NeediestFirstPolicy, RandomPolicy
from allocate.evaluation import TEST_SEEDS, evaluate_policy
from allocate.training import load_agent

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = [
    ("return_mean", "return", "{:8.2f}"),
    ("success_rate", "balanced", "{:8.0%}"),
    ("steps_mean", "steps", "{:6.1f}"),
    ("final_gini_mean", "final gini", "{:10.3f}"),
    ("final_share_below_mean", "below fair", "{:10.1%}"),
    ("redistributions_mean", "redistributions", "{:9.1f}"),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "model.zip")
    parser.add_argument("--episodes", type=int, default=len(TEST_SEEDS), help=f"at most {len(TEST_SEEDS)}")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "evaluation.json")
    parser.add_argument("--min-success", type=float, default=None,
                        help="exit with an error if the trained agent balances fewer episodes than this share")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    seeds = TEST_SEEDS[: args.episodes]

    agent = load_agent(args.model)
    agent_name = f"agent_{agent.name}"
    policies = {
        "random": RandomPolicy(seed=0),
        "even_split": EvenSplitPolicy(),
        "neediest_first": NeediestFirstPolicy(),
        agent_name: agent,
    }
    results = {}
    for name, policy in policies.items():
        results[name] = evaluate_policy(policy, seeds=seeds)
        logging.info("evaluated %s", name)

    print(f"\n{len(seeds)} test episodes (seeds {seeds[0]}-{seeds[-1]})\n")
    print(f"{'policy':<16}" + "".join(f"{label:>16}" for _, label, _ in COLUMNS))
    for name, summary in results.items():
        print(f"{name:<16}" + "".join(f"{fmt.format(summary[key]):>16}" for key, _, fmt in COLUMNS))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"test_seeds": [seeds[0], seeds[-1]], "policies": results}, indent=2))
    print(f"\nSaved {args.output}")

    if args.min_success is not None:
        success = results[agent_name]["success_rate"]
        if success < args.min_success:
            sys.exit(f"{agent_name} balanced {success:.0%} of episodes, below the required {args.min_success:.0%}")
        print(f"{agent_name} balanced {success:.0%} of episodes (required {args.min_success:.0%})")


if __name__ == "__main__":
    main()
