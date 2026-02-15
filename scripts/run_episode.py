#!/usr/bin/env python3
"""Run a single episode with a random policy and print results.

Usage:
    python scripts/run_episode.py
    python scripts/run_episode.py --seed 0 --time_limit 5 --max_steps 200
    python scripts/run_episode.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.env_helpers import make_environment, run_episode

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--time_limit", type=float, default=10.0,
        help="Episode time limit in seconds (default: 10.0).",
    )
    parser.add_argument(
        "--max_steps", type=int, default=500,
        help="Maximum steps per episode (default: 500).",
    )
    args = parser.parse_args()

    logger.info("Building environment (seed=%s, time_limit=%.1f)...", args.seed, args.time_limit)
    env = make_environment(time_limit=args.time_limit, random_state=args.seed)

    logger.info("Running episode with random policy (max_steps=%d)...", args.max_steps)
    result = run_episode(env, policy=None, max_steps=args.max_steps)

    logger.info("Episode finished — steps: %d, total_reward: %.4f",
                result["num_steps"], result["total_reward"])


if __name__ == "__main__":
    main()
