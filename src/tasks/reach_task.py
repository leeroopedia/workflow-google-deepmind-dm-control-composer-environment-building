"""A simple "reach the target" task using the Composer framework.

The agent (a free-floating ball) must move to the target sphere.
Reward is based on the negative Euclidean distance between the ball
and the target, scaled through a tolerance function so that the
reward lies in [0, 1].
"""

import collections
from typing import Optional

import numpy as np
from dm_control import composer
from dm_control.composer.observation.observable import base as observable_base
from dm_control.utils import rewards

from src.arenas.empty_arena import EmptyArena
from src.entities.ball_entity import BallEntity
from src.entities.target_entity import TargetEntity


class ReachTask(composer.Task):
    """Move a ball entity to a randomly placed target.

    At the start of each episode the target is placed at a random position
    within a configurable spawn region.  The reward is ``1.0`` when the ball
    is within ``success_threshold`` of the target and decays smoothly with
    distance via ``dm_control.utils.rewards.tolerance``.

    Args:
        arena: The arena to use.  Defaults to a new :class:`EmptyArena`.
        ball: The ball entity.  Defaults to a new :class:`BallEntity`.
        target: The target entity.  Defaults to a new :class:`TargetEntity`.
        spawn_range: Half-extent of the uniform spawn region along x and y.
        success_threshold: Distance (m) at which the reward is 1.0.
        control_timestep: Agent control timestep in seconds.
        physics_timestep: Physics simulation timestep in seconds.
    """

    def __init__(
        self,
        arena: Optional[EmptyArena] = None,
        ball: Optional[BallEntity] = None,
        target: Optional[TargetEntity] = None,
        spawn_range: float = 1.0,
        success_threshold: float = 0.05,
        control_timestep: float = 0.02,
        physics_timestep: float = 0.002,
    ) -> None:
        self._arena = arena or EmptyArena()
        self._ball = ball or BallEntity()
        self._target = target or TargetEntity()
        self._spawn_range = spawn_range
        self._success_threshold = success_threshold

        # Attach entities to the arena.
        self._arena.add_free_entity(self._ball)
        self._arena.add_free_entity(self._target)

        # Enable observables.
        self._ball.observables.position.enabled = True
        self._ball.observables.velocity.enabled = True
        self._target.observables.position.enabled = True

        # Task-level observables.
        self._task_observables: collections.OrderedDict = collections.OrderedDict()

        # Timesteps.
        self.set_timesteps(
            control_timestep=control_timestep,
            physics_timestep=physics_timestep,
        )

    # ------------------------------------------------------------------
    # Required abstract properties / methods
    # ------------------------------------------------------------------

    @property
    def root_entity(self) -> composer.Entity:
        return self._arena

    @property
    def task_observables(self) -> collections.OrderedDict:
        return self._task_observables

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------

    def initialize_episode(
        self, physics: "mjcf.Physics", random_state: np.random.RandomState
    ) -> None:
        """Randomise the target position at the start of each episode."""
        target_x = random_state.uniform(-self._spawn_range, self._spawn_range)
        target_y = random_state.uniform(-self._spawn_range, self._spawn_range)
        target_pos = np.array([target_x, target_y, 0.1])

        # Set target body position via the physics binding.
        physics.bind(self._target.body).pos[:] = target_pos

        # Place ball at the origin.
        physics.bind(self._ball.body).pos[:] = [0.0, 0.0, 0.1]

    # ------------------------------------------------------------------
    # Reward and termination
    # ------------------------------------------------------------------

    def get_reward(self, physics: "mjcf.Physics") -> float:
        """Return a reward in [0, 1] based on ball-to-target distance."""
        ball_pos = physics.bind(self._ball.body).xpos
        target_pos = physics.bind(self._target.body).xpos
        distance = np.linalg.norm(ball_pos - target_pos)

        return float(
            rewards.tolerance(
                distance,
                bounds=(0.0, self._success_threshold),
                margin=self._success_threshold * 4,
                sigmoid="gaussian",
                value_at_margin=0.1,
            )
        )

    def should_terminate_episode(self, physics: "mjcf.Physics") -> bool:
        """Terminate when the ball is within the success threshold."""
        ball_pos = physics.bind(self._ball.body).xpos
        target_pos = physics.bind(self._target.body).xpos
        distance = np.linalg.norm(ball_pos - target_pos)
        return bool(distance < self._success_threshold)

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def ball(self) -> BallEntity:
        return self._ball

    @property
    def target(self) -> TargetEntity:
        return self._target
