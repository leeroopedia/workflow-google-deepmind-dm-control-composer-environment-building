"""Convenience functions for assembling and interacting with Composer environments.

These helpers reduce boilerplate when building, inspecting, and running
episodes in a Composer environment.
"""

from typing import Any, Callable, Optional

import numpy as np
from dm_control import composer

from src.arenas.empty_arena import EmptyArena
from src.entities.ball_entity import BallEntity
from src.entities.target_entity import TargetEntity
from src.tasks.reach_task import ReachTask


def make_environment(
    time_limit: float = 10.0,
    random_state: Optional[int] = None,
    spawn_range: float = 1.0,
    success_threshold: float = 0.05,
    control_timestep: float = 0.02,
    physics_timestep: float = 0.002,
) -> composer.Environment:
    """Build a ready-to-use Composer environment with the reach task.

    Args:
        time_limit: Episode time limit in seconds.
        random_state: RNG seed for reproducibility.
        spawn_range: Half-extent of the target spawn region.
        success_threshold: Distance at which reward reaches 1.0.
        control_timestep: Agent control timestep in seconds.
        physics_timestep: Physics simulation timestep in seconds.

    Returns:
        A ``composer.Environment`` wrapping a :class:`ReachTask`.
    """
    arena = EmptyArena()
    ball = BallEntity()
    target = TargetEntity()

    task = ReachTask(
        arena=arena,
        ball=ball,
        target=target,
        spawn_range=spawn_range,
        success_threshold=success_threshold,
        control_timestep=control_timestep,
        physics_timestep=physics_timestep,
    )

    return composer.Environment(
        task=task,
        time_limit=time_limit,
        random_state=random_state,
    )


def inspect_environment(env: composer.Environment) -> dict[str, Any]:
    """Return a summary dict describing the environment's specs.

    Args:
        env: A Composer environment.

    Returns:
        A dictionary with keys ``action_spec``, ``observation_spec``,
        ``reward_spec``, and ``discount_spec``.
    """
    return {
        "action_spec": env.action_spec(),
        "observation_spec": env.observation_spec(),
        "reward_spec": env.reward_spec(),
        "discount_spec": env.discount_spec(),
    }


def run_episode(
    env: composer.Environment,
    policy: Optional[Callable[[Any], np.ndarray]] = None,
    max_steps: int = 1000,
) -> dict[str, Any]:
    """Run a single episode, optionally using *policy*.

    If *policy* is ``None`` a random policy is used.

    Args:
        env: The Composer environment.
        policy: A callable mapping a ``dm_env.TimeStep`` to an action array.
        max_steps: Safety limit on the number of steps.

    Returns:
        A dictionary with ``total_reward``, ``num_steps``, and ``observations``
        (a list of observation dicts).
    """
    action_spec = env.action_spec()
    timestep = env.reset()

    total_reward = 0.0
    observations: list[dict] = []
    step_count = 0

    while not timestep.last() and step_count < max_steps:
        if policy is not None:
            action = policy(timestep)
        else:
            action = np.random.uniform(
                action_spec.minimum, action_spec.maximum, size=action_spec.shape
            )

        timestep = env.step(action)
        total_reward += timestep.reward or 0.0
        observations.append(timestep.observation)
        step_count += 1

    return {
        "total_reward": total_reward,
        "num_steps": step_count,
        "observations": observations,
    }
