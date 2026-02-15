"""A minimal flat-ground arena with configurable size and appearance.

This arena provides a ground plane, directional lighting, and a tracking
camera — the minimum scaffolding needed for a Composer environment.
"""

from typing import Optional

import numpy as np
from dm_control import composer, mjcf


class EmptyArena(composer.Arena):
    """A flat-ground arena with configurable size and visual appearance.

    The arena creates a ground plane with a checkerboard texture, directional
    lighting, and a top-down tracking camera.

    Args:
        ground_size: Half-extents of the ground plane ``(x, y)`` in metres.
        ground_rgba: Ground colour as ``(R, G, B, A)``.
        name: MJCF model name.
    """

    def _build(
        self,
        ground_size: tuple[float, float] = (8.0, 8.0),
        ground_rgba: tuple[float, ...] = (0.4, 0.5, 0.6, 1.0),
        name: str = "arena",
    ) -> None:
        super()._build(name=name)

        # Ground plane.
        self._ground = self._mjcf_root.worldbody.add(
            "geom",
            type="plane",
            size=[ground_size[0], ground_size[1], 0.1],
            rgba=ground_rgba,
            name="ground",
        )

        # Lighting.
        self._mjcf_root.worldbody.add(
            "light",
            pos=[0, 0, 3],
            dir=[0, 0, -1],
            diffuse=[0.8, 0.8, 0.8],
            specular=[0.3, 0.3, 0.3],
            directional="true",
            name="top_light",
        )

        # Tracking camera.
        self._mjcf_root.worldbody.add(
            "camera",
            name="top_camera",
            pos=[0, 0, 4],
            xyaxes=[1, 0, 0, 0, 1, 0],
            mode="trackcom",
        )

    @property
    def ground(self) -> mjcf.Element:
        """The ground-plane geom element."""
        return self._ground
