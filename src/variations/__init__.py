"""Domain-randomization utilities built on the Composer variation system."""

from src.variations.randomizers import (
    apply_color_randomization,
    apply_size_randomization,
    build_mjcf_variator,
)

__all__ = [
    "apply_color_randomization",
    "apply_size_randomization",
    "build_mjcf_variator",
]
