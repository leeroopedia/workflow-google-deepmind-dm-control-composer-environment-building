"""A visual-only target sphere that the agent should reach.

This entity has no mass and does not interact physically; it is rendered as
a translucent sphere and used purely as a goal indicator.
"""

from typing import Optional

import numpy as np
from dm_control import composer, mjcf
from dm_control.composer import define
from dm_control.composer.observation.observable import mjcf as mjcf_observable


class TargetObservables(composer.Observables):
    """Observables for the TargetEntity."""

    @define.observable
    def position(self) -> mjcf_observable.MJCFFeature:
        return mjcf_observable.MJCFFeature("xpos", self._entity.body)


class TargetEntity(composer.Entity):
    """A visual-only target sphere used as a goal indicator.

    The target has no physical interaction (contype/conaffinity = 0) and is
    rendered as a translucent sphere.  Its position can be set
    programmatically during ``initialize_episode``.

    Args:
        radius: Target sphere radius in metres.
        rgba: Colour as (R, G, B, A).
        name: Optional entity name for MJCF scoping.
    """

    def _build(
        self,
        radius: float = 0.1,
        rgba: tuple[float, ...] = (0.0, 1.0, 0.0, 0.5),
        name: Optional[str] = "target",
    ) -> None:
        self._mjcf_root = mjcf.RootElement(model=name)
        self._body = self._mjcf_root.worldbody.add("body", name="target_body")
        self._body.add(
            "geom",
            type="sphere",
            size=[radius],
            rgba=rgba,
            contype=0,
            conaffinity=0,
            name="target_geom",
        )
        # A site at the target centre, useful for distance computations.
        self._site = self._body.add("site", name="target_site", size=[0.005])

    @property
    def mjcf_model(self) -> mjcf.RootElement:
        return self._mjcf_root

    @property
    def body(self) -> mjcf.Element:
        """The target's main body element."""
        return self._body

    @property
    def site(self) -> mjcf.Element:
        """A site at the target centre for distance computations."""
        return self._site

    def _build_observables(self) -> TargetObservables:
        return TargetObservables(self)

    def set_position(self, physics: "mjcf.Physics", position: np.ndarray) -> None:
        """Teleport the target to *position* (3-vector)."""
        physics.bind(self._body).mocap_pos[:] = position
