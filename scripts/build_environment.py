#!/usr/bin/env python3
"""Build and run a Composer environment end-to-end.

This is the main entry point that demonstrates the full workflow:
  1. Define entities (ball, target)
  2. Create an arena
  3. Define a task (reach)
  4. Configure observables
  5. Optionally apply domain randomization
  6. Assemble and launch the environment

Usage:
    python scripts/build_environment.py
    python scripts/build_environment.py --time_limit 20 --seed 42
    python scripts/build_environment.py --randomize --num_episodes 5
    python scripts/build_environment.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Ensure project root is on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dm_control import composer
from dm_control.composer.variation import MJCFVariator, distributions

from src.arenas.empty_arena import EmptyArena
from src.entities.ball_entity import BallEntity
from src.entities.target_entity import TargetEntity
from src.observables.config import configure_observables
from src.tasks.reach_task import ReachTask
from src.utils.env_helpers import inspect_environment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_task(args: argparse.Namespace) -> ReachTask:
    """Construct entities, arena, and task from CLI arguments."""
    # Step 1 — Define entities.
    logger.info("Step 1: Creating ball and target entities.")
    ball = BallEntity(radius=0.05, mass=0.1, rgba=(0.2, 0.4, 0.9, 1.0))
    target = TargetEntity(radius=0.1, rgba=(0.0, 1.0, 0.0, 0.5))

    # Step 2 — Define the arena.
    logger.info("Step 2: Creating empty arena.")
    arena = EmptyArena(ground_size=(4.0, 4.0))

    # Step 3 — Define the task.
    logger.info("Step 3: Defining the reach task.")
    task = ReachTask(
        arena=arena,
        ball=ball,
        target=target,
        spawn_range=args.spawn_range,
        success_threshold=args.success_threshold,
        control_timestep=0.02,
        physics_timestep=0.002,
    )

    # Step 4 — Configure observables.
    logger.info("Step 4: Configuring observables.")
    configure_observables(ball, {
        "position": {"enabled": True, "update_interval": 1},
        "velocity": {"enabled": True, "update_interval": 1},
    })
    configure_observables(target, {
        "position": {"enabled": True, "update_interval": 1},
    })

    # Step 5 — Optionally apply domain randomization.
    if args.randomize:
        logger.info("Step 5: Applying domain randomization to ball colour and arena ground.")
        variator = MJCFVariator()
        # Randomize ball colour each episode.
        ball_geom = ball.mjcf_model.find("geom", "ball_geom")
        variator.bind_attributes(
            ball_geom,
            rgba=distributions.Uniform(low=0.0, high=1.0),
        )
        # Randomize ground colour.
        variator.bind_attributes(
            arena.ground,
            rgba=distributions.Uniform(low=0.2, high=0.8),
        )
        # Store variator on the task so it can be applied during episode init.
        task._variator = variator  # type: ignore[attr-defined]

        # Monkey-patch initialize_episode_mjcf to apply variations.
        original_init_mjcf = task.initialize_episode_mjcf

        def _init_mjcf_with_variations(random_state: np.random.RandomState) -> None:
            variator.apply_variations(random_state)
            if original_init_mjcf is not None:
                original_init_mjcf(random_state)

        task.initialize_episode_mjcf = _init_mjcf_with_variations  # type: ignore[assignment]
    else:
        logger.info("Step 5: Skipping domain randomization (use --randomize to enable).")

    return task


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--time_limit", type=float, default=10.0,
        help="Episode time limit in seconds (default: 10.0).",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--spawn_range", type=float, default=1.0,
        help="Half-extent of the target spawn region (default: 1.0).",
    )
    parser.add_argument(
        "--success_threshold", type=float, default=0.05,
        help="Distance threshold for success (default: 0.05).",
    )
    parser.add_argument(
        "--randomize", action="store_true",
        help="Enable domain randomization of colours.",
    )
    parser.add_argument(
        "--num_episodes", type=int, default=3,
        help="Number of episodes to run (default: 3).",
    )
    parser.add_argument(
        "--max_steps", type=int, default=500,
        help="Maximum steps per episode (default: 500).",
    )
    args = parser.parse_args()

    # Build the task (Steps 1-5).
    task = build_task(args)

    # Step 6 — Assemble the Composer environment.
    logger.info("Step 6: Assembling the Composer environment.")
    env = composer.Environment(
        task=task,
        time_limit=args.time_limit,
        random_state=args.seed,
    )

    # Inspect the environment.
    specs = inspect_environment(env)
    logger.info("Action spec: %s", specs["action_spec"])
    logger.info("Observation keys: %s", list(specs["observation_spec"].keys()))

    # Run episodes.
    action_spec = env.action_spec()
    for ep in range(args.num_episodes):
        timestep = env.reset()
        total_reward = 0.0
        step_count = 0

        while not timestep.last() and step_count < args.max_steps:
            action = np.random.uniform(
                action_spec.minimum, action_spec.maximum, size=action_spec.shape
            )
            timestep = env.step(action)
            total_reward += timestep.reward or 0.0
            step_count += 1

        logger.info(
            "Episode %d/%d — steps: %d, total_reward: %.4f",
            ep + 1,
            args.num_episodes,
            step_count,
            total_reward,
        )

    logger.info("Completed successfully!")


if __name__ == "__main__":
    main()
