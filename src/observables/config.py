"""Helper functions for bulk-configuring observables on entities.

These utilities make it easy to enable/disable observables and to set
update intervals, buffer sizes, delays, and aggregators in a declarative
style.
"""

from typing import Any, Optional, Sequence

from dm_control import composer


def enable_observables(
    entity: composer.Entity,
    names: Optional[Sequence[str]] = None,
    enabled: bool = True,
) -> None:
    """Enable or disable observables on *entity*.

    Args:
        entity: The Composer entity whose observables to configure.
        names: Observable names to toggle.  If ``None``, all observables
            are affected.
        enabled: Whether to enable (``True``) or disable (``False``).
    """
    observables = entity.observables
    targets = names if names is not None else list(observables.as_dict().keys())
    for name in targets:
        obs = getattr(observables, name)
        obs.enabled = enabled


def configure_observables(
    entity: composer.Entity,
    settings: dict[str, dict[str, Any]],
) -> None:
    """Apply per-observable settings on *entity*.

    Args:
        entity: The Composer entity.
        settings: Mapping from observable name to keyword arguments
            accepted by ``Observable.configure``.  For example::

                configure_observables(ball, {
                    "position": {"enabled": True, "update_interval": 2},
                    "velocity": {"enabled": True, "buffer_size": 3},
                })
    """
    for name, kwargs in settings.items():
        obs = getattr(entity.observables, name)
        obs.configure(**kwargs)
