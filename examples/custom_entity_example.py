#!/usr/bin/env python3
"""Example: creating a custom Entity from scratch.

Demonstrates how to subclass ``composer.Entity`` with a programmatically
built MJCF model and custom observables.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dm_control import composer, mjcf
from dm_control.composer import define
from dm_control.composer.observation.observable import mjcf as mjcf_observable


# ---------------------------------------------------------------
# 1. Define a custom entity
# ---------------------------------------------------------------

class BoxObservables(composer.Observables):
    """Observables for a box entity."""

    @define.observable
    def position(self):
        return mjcf_observable.MJCFFeature("xpos", self._entity.body)


class BoxEntity(composer.Entity):
    """A coloured box that can float freely."""

    def _build(self, size=0.05, rgba=(0.8, 0.2, 0.2, 1.0), name="box"):
        self._mjcf_root = mjcf.RootElement(model=name)
        self._body = self._mjcf_root.worldbody.add("body", name="box_body")
        self._body.add(
            "geom", type="box", size=[size, size, size],
            mass=0.2, rgba=rgba, name="box_geom",
        )

    @property
    def mjcf_model(self):
        return self._mjcf_root

    @property
    def body(self):
        return self._body

    def _build_observables(self):
        return BoxObservables(self)


# ---------------------------------------------------------------
# 2. Use the entity in an environment
# ---------------------------------------------------------------

def main():
    from src.arenas.empty_arena import EmptyArena
    from src.tasks.reach_task import ReachTask

    arena = EmptyArena()
    box = BoxEntity(size=0.04, rgba=(0.1, 0.6, 0.9, 1.0))
    box.observables.position.enabled = True

    # We can still use the reach task — just swap in our box as the "ball".
    # The task only needs entities with a `body` property.
    from src.entities.target_entity import TargetEntity

    target = TargetEntity()
    task = ReachTask(arena=arena, ball=box, target=target)

    env = composer.Environment(task=task, time_limit=5.0, random_state=0)
    timestep = env.reset()

    print("Observation keys:", list(timestep.observation.keys()))
    print("Action spec shape:", env.action_spec().shape)
    print("Custom entity successfully used in Composer environment.")


if __name__ == "__main__":
    main()
