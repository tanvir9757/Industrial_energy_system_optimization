"""Demand-reduction effect. -> Less need for a sink. (for example a process, building, etc.)

This effect captures the common "Bedarfsreduktion" mechanism:

Given a baseline demand time series d_{t,τ} at a sink (process, building, etc.),
introduce a binary decision z_{i,t} and reduce the demand when implemented.

A common linear form is

    x_{t,τ} = d_{t,τ} * (1 - ρ * z_{i,t})

with reduction fraction ρ in [0, 1]. Alternative parameterizations (absolute
reduction, bounded reduction, multi-step decisions) can be added later.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable

from eta_measures.effects.base import Effect
from eta_measures.graph_ids import CommodityId, TargetId, parse_commodity, parse_target_id


@dataclass(frozen=True, slots=True, kw_only=True)
class DemandReduction(Effect):
    """Scale down a baseline demand at a target sink.

    Attributes
    ----------
    target_id:
        Identifier of the demand location in the *energy-system model* (e.g.
        sink node id, or a dedicated "demand arc" id). The eta_measures package
        does not define the energy graph itself, so this stays a string.
    commodity:
        Name of the network/medium affected, e.g. "electricity", "gas",
        "steam_13bar", "hot_water", "cold_water", "compressed_air".
    reduction_fraction:
        Relative reduction ρ ∈ [0, 1].
    """

    target_id: TargetId
    commodity: CommodityId
    reduction_fraction: float

    def __post_init__(self) -> None:
        # Allow convenient construction from strings, but store the normalized parsed form.
        if isinstance(self.target_id, str):
            object.__setattr__(self, "target_id", parse_target_id(self.target_id))
        elif not isinstance(self.target_id, TargetId):
            raise TypeError("target_id must be a target-id string or a TargetId instance.")
        allowed_kinds = {"sink"}
        if self.target_id.kind not in allowed_kinds:
            raise ValueError(
                f"DemandReduction target_id must be one of {sorted(allowed_kinds)}, got {self.target_id.kind!r}."
            )
        # Allow convenient construction from strings, but store the normalized enum.
        if isinstance(self.commodity, str):
            object.__setattr__(self, "commodity", parse_commodity(self.commodity))

        if not (0.0 <= self.reduction_fraction <= 1.0):
            raise ValueError("reduction_fraction must be within [0, 1].")

    def describe(self) -> dict[str, object]:
        """Return a solver-agnostic, JSON-like description of this effect."""

        return {
            "kind": "demand_reduction",
            "name": self.name,
            "target_id": str(self.target_id),
            "commodity": self.commodity.value,
            "reduction_fraction": float(self.reduction_fraction),
            "notes": self.notes,
        }

    def apply_to_baseline(self, baseline: Iterable[float], *, implemented: bool) -> list[float]:
        """Apply the effect to a baseline demand series (numeric sanity-check helper).

        This is **not** the MILP coupling. It's only meant for quick verification and
        notebook demos: the returned series equals the baseline when not implemented,
        and is scaled by (1 - ρ) when implemented.
        """

        factor = 1.0 - float(self.reduction_fraction) if implemented else 1.0
        return [float(x) * factor for x in baseline]
