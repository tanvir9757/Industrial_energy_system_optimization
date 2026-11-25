"""Core effect types.

Effects are small, typed specifications of model impacts. They are meant to be
translated into variables/constraints in an energy-system MIP later.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class Effect:
    """Base class for solver-agnostic effect specifications."""

    name: str
    notes: str = ""
