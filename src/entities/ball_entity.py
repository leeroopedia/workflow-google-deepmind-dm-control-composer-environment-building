"""A simple sphere entity that can move freely in the arena.

This entity demonstrates the core Entity pattern: wrapping a programmatically
generated MJCF model, exposing observables, and providing lifecycle hooks.
"""

from typing import Optional

import numpy as np
from dm_control import composer, mjcf
from dm_control.composer import define
from dm_control.composer.observation.observable import mjcf as mjcf_observable


class BallObservables(composer.Observables):
    """Observables for the BallEntity."""

    @define.observable
    def position(self) -> mjcf_observable.MJCFFeature:
        return mjcf_observable.MJCFFeature("xpos", self._entity.body)

    @define.observable
    def velocity(self) -> mjcf_observable.MJCFFeature:
        return mjcf_observable.MJCFFeature("cvel", self._entity.body)


class BallEntity(composer.Entity):
    """A free-floating sphere with position and velocity observables.

    This entity creates a simple sphere body with a geom, suitable for
    demonstrating the Composer Entity pattern and for use as a prop in
    custom environments.

    Args:
        radius: Sphere radius in metres.
        mass: Sphere mass in kg.
        rgba: Colour as (R, G, B, A) each in [0, 1].
        name: Optional entity name used for MJCF scoping.
    """

    def _build(
        self,
        radius: float = 0.05,
        mass: float = 0.1,
        rgba: tuple[float, ...] = (1.0, 0.0, 0.0, 1.0),
        name: Optional[str] = "ball",
    ) -> None:
        self._mjcf_root = mjcf.RootElement(model=name)
        self._body = self._mjcf_root.worldbody.add("body", name="ball_body")
        self._body.add(
            "geom",
            type="sphere",
            size=[radius],
            mass=mass,
            rgba=rgba,
            name="ball_geom",
        )

    @property
    def mjcf_model(self) -> mjcf.RootElement:
        return self._mjcf_root

    @property
    def body(self) -> mjcf.Element:
        """The ball's main body element."""
        return self._body

    def _build_observables(self) -> BallObservables:
        return BallObservables(self)
