"""Pre-built domain-randomization helpers using the Composer variation system.

These functions wrap ``MJCFVariator`` and common distributions to simplify
the most frequent randomization patterns: colour, size, and generic
attribute variation.
"""

from typing import Any, Optional, Sequence

import numpy as np
from dm_control import mjcf
from dm_control.composer.variation import MJCFVariator
from dm_control.composer.variation import distributions


def build_mjcf_variator(
    bindings: Sequence[tuple[mjcf.Element, dict[str, Any]]],
) -> MJCFVariator:
    """Create an :class:`MJCFVariator` from a list of ``(element, attrs)`` pairs.

    Args:
        bindings: Each entry is ``(mjcf_element, attribute_dict)`` where
            *attribute_dict* maps MJCF attribute names to
            ``Variation`` instances or fixed values.

    Returns:
        A configured ``MJCFVariator`` ready to call
        ``apply_variations(random_state)``.

    Example::

        variator = build_mjcf_variator([
            (geom_element, {"rgba": distributions.Uniform(low=0.0, high=1.0)}),
        ])
        variator.apply_variations(random_state)
    """
    variator = MJCFVariator()
    for element, attrs in bindings:
        variator.bind_attributes(element, **attrs)
    return variator


def apply_color_randomization(
    variator: MJCFVariator,
    geom: mjcf.Element,
    low: float = 0.0,
    high: float = 1.0,
) -> MJCFVariator:
    """Bind uniform RGBA randomization to *geom*.

    Args:
        variator: An existing ``MJCFVariator`` to extend.
        geom: The MJCF geom element whose ``rgba`` to randomize.
        low: Lower bound for each RGBA channel.
        high: Upper bound for each RGBA channel.

    Returns:
        The same *variator*, for chaining.
    """
    variator.bind_attributes(
        geom,
        rgba=distributions.Uniform(low=low, high=high),
    )
    return variator


def apply_size_randomization(
    variator: MJCFVariator,
    geom: mjcf.Element,
    mean: float = 0.05,
    std: float = 0.01,
) -> MJCFVariator:
    """Bind normal-distributed size randomization to *geom*.

    Args:
        variator: An existing ``MJCFVariator`` to extend.
        geom: The MJCF geom element whose ``size`` to randomize.
        mean: Mean of the normal distribution for geom size.
        std: Standard deviation.

    Returns:
        The same *variator*, for chaining.
    """
    variator.bind_attributes(
        geom,
        size=distributions.Normal(loc=mean, scale=std),
    )
    return variator
