#!/usr/bin/env python3
"""Example: applying domain randomization with MJCFVariator.

Shows how to randomize visual and physical properties at each episode
reset using the Composer variation system.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dm_control import composer
from dm_control.composer.variation import MJCFVariator, distributions

from src.arenas.empty_arena import EmptyArena
from src.entities.ball_entity import BallEntity
from src.entities.target_entity import TargetEntity
from src.tasks.reach_task import ReachTask


def main():
    # Build standard components.
    arena = EmptyArena()
    ball = BallEntity()
    target = TargetEntity()
    task = ReachTask(arena=arena, ball=ball, target=target)

    # Create a variator and bind randomizations.
    variator = MJCFVariator()

    ball_geom = ball.mjcf_model.find("geom", "ball_geom")
    variator.bind_attributes(
        ball_geom,
        rgba=distributions.Uniform(low=0.0, high=1.0),
    )

    ground_geom = arena.ground
    variator.bind_attributes(
        ground_geom,
        rgba=distributions.Uniform(low=0.2, high=0.8),
    )

    # Patch the task to apply variations before each episode.
    original_init_mjcf = task.initialize_episode_mjcf

    def _init_with_variation(random_state):
        variator.apply_variations(random_state)
        if original_init_mjcf is not None:
            original_init_mjcf(random_state)

    task.initialize_episode_mjcf = _init_with_variation

    # Build the environment and run a few episodes.
    env = composer.Environment(task=task, time_limit=5.0, random_state=42)

    for episode in range(3):
        timestep = env.reset()
        step = 0
        while not timestep.last() and step < 100:
            action = np.random.uniform(
                env.action_spec().minimum,
                env.action_spec().maximum,
                size=env.action_spec().shape,
            )
            timestep = env.step(action)
            step += 1
        print(f"Episode {episode + 1}: {step} steps, reward={timestep.reward}")

    print("Domain randomization example completed.")


if __name__ == "__main__":
    main()
