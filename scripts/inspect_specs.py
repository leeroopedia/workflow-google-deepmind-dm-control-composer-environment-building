#!/usr/bin/env python3
"""Inspect the action and observation specs of a Composer environment.

Usage:
    python scripts/inspect_specs.py
    python scripts/inspect_specs.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.env_helpers import inspect_environment, make_environment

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
    args = parser.parse_args()

    env = make_environment(random_state=args.seed)
    specs = inspect_environment(env)

    print("\n=== Action Spec ===")
    aspec = specs["action_spec"]
    print(f"  shape:   {aspec.shape}")
    print(f"  dtype:   {aspec.dtype}")
    print(f"  minimum: {aspec.minimum}")
    print(f"  maximum: {aspec.maximum}")

    print("\n=== Observation Spec ===")
    for name, ospec in specs["observation_spec"].items():
        print(f"  {name}:")
        print(f"    shape: {ospec.shape}")
        print(f"    dtype: {ospec.dtype}")

    print("\n=== Reward Spec ===")
    print(f"  {specs['reward_spec']}")

    print("\n=== Discount Spec ===")
    print(f"  {specs['discount_spec']}")


if __name__ == "__main__":
    main()
