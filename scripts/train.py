"""Train DQN and PPO agents on the resource allocation environment.

Results go to --output-dir (default runs/, which git ignores). The committed artifacts/
folder and the browser data in docs/data/ change only with --publish.

Usage:
    python scripts/train.py                          # DQN (3 seeds, 150k steps) and PPO (5 seeds, 120k steps)
    python scripts/train.py --publish                # same, then publish the selected model
    python scripts/train.py --algo ppo --seeds 0 --timesteps 50000 --output-dir runs/quick
    python scripts/train.py --algo ppo --step-cost 0.05 --output-dir runs/step-cost   # charge every move
    python scripts/train.py --summarise-only         # pick the best of the finished runs again
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from allocate.training import (
    ALGORITHMS,
    DEFAULT_SEEDS,
    DEFAULT_TIMESTEPS,
    export_ppo,
    export_test_grids,
    summarise_runs,
    train_run,
)

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help=f"default: {DEFAULT_SEEDS}")
    parser.add_argument("--timesteps", type=int, default=None, help=f"default: {DEFAULT_TIMESTEPS}")
    parser.add_argument("--eval-freq", type=int, default=10_000, help="steps between validation evaluations")
    parser.add_argument("--step-cost", type=float, default=0.0,
                        help="extra cost per training step, so wasted moves always cost something (default: 0)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs",
                        help="per-run checkpoints, the selected model.zip and metrics.json (default: runs/)")
    parser.add_argument("--publish", action="store_true",
                        help="also copy model.zip and metrics.json to artifacts/ and write the browser data "
                             "(docs/data/ppo-policy.json, docs/data/test-grids.json)")
    parser.add_argument("--force", action="store_true", help="retrain runs that already finished")
    parser.add_argument("--summarise-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    if not args.summarise_only:
        for algo in args.algo:
            for seed in args.seeds or DEFAULT_SEEDS[algo]:
                if (args.output_dir / f"{algo}_seed{seed}" / "summary.json").exists() and not args.force:
                    logging.info("Skipping %s seed %d (already trained; use --force to retrain)", algo, seed)
                    continue
                train_run(algo, seed, args.timesteps or DEFAULT_TIMESTEPS[algo], args.eval_freq, args.output_dir,
                          args.step_cost)
    summarise_runs(args.output_dir)
    if args.publish:
        artifacts = ROOT / "artifacts"
        for name in ("model.zip", "metrics.json"):
            shutil.copyfile(args.output_dir / name, artifacts / name)
        export_ppo(artifacts / "model.zip", ROOT / "docs" / "data" / "ppo-policy.json")
        export_test_grids(ROOT / "docs" / "data" / "test-grids.json")
        logging.info("Published model.zip and metrics.json to %s and the browser data to docs/data", artifacts)


if __name__ == "__main__":
    main()
