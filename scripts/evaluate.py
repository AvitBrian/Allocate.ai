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
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from allocate.baselines import EvenSplitPolicy, NeediestFirstPolicy, RandomPolicy  # noqa: E402
from allocate.evaluation import TEST_SEEDS, evaluate_policy  # noqa: E402

COLUMNS = [
    ("return_mean", "return", "{:8.2f}"),
    ("success_rate", "balanced", "{:8.0%}"),
    ("steps_mean", "steps", "{:6.1f}"),
    ("final_gini_mean", "final gini", "{:10.3f}"),
    ("final_share_below_mean", "below fair", "{:10.1%}"),
    ("legacy_return_mean", "legacy reward", "{:9.1f}"),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "model.zip")
    parser.add_argument("--episodes", type=int, default=len(TEST_SEEDS), help=f"at most {len(TEST_SEEDS)}")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "evaluation.json")
    parser.add_argument("--min-success", type=float, default=None,
                        help="exit with an error if the trained agent balances fewer episodes than this share")
    args = parser.parse_args()
    if not 1 <= args.episodes <= len(TEST_SEEDS):
        parser.error(f"--episodes must be between 1 and {len(TEST_SEEDS)}")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    seeds = TEST_SEEDS[: args.episodes]

    policies = {
        "random": RandomPolicy(seed=0),
        "even_split": EvenSplitPolicy(),
        "neediest_first": NeediestFirstPolicy(),
    }
    if args.model.exists():
        import torch

        from allocate.training import load_agent

        torch.set_num_threads(1)
        agent = load_agent(args.model)
        policies[f"agent_{agent.name}"] = agent
    elif args.min_success is not None:
        sys.exit(f"No trained model at {args.model}")
    else:
        logging.warning("No trained model at %s; run python scripts/train.py first", args.model)

    results = {}
    for name, policy in policies.items():
        results[name] = evaluate_policy(policy, seeds=seeds)
        logging.info("evaluated %s", name)

    print(f"\n{len(seeds)} test episodes (seeds {seeds[0]}-{seeds[-1]})\n")
    print(f"{'policy':<16}" + "".join(f"{label:>12}" for _, label, _ in COLUMNS))
    for name, summary in results.items():
        print(f"{name:<16}" + "".join(f"{fmt.format(summary[key]):>12}" for key, _, fmt in COLUMNS))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"test_seeds": [seeds[0], seeds[-1]], "policies": results}, indent=2))
    print(f"\nSaved {args.output}")

    if args.min_success is not None:
        agent_name = next(name for name in results if name.startswith("agent_"))
        success = results[agent_name]["success_rate"]
        if success < args.min_success:
            sys.exit(f"{agent_name} balanced {success:.0%} of episodes, below the required {args.min_success:.0%}")
        print(f"{agent_name} balanced {success:.0%} of episodes (required {args.min_success:.0%})")


if __name__ == "__main__":
    main()
