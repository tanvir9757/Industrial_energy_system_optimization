"""Recovery-potential effect.

This effect describes a recoverable source-to-sink coupling potential without
committing to a concrete solver formulation. It is intended for measures such
as waste-heat recovery, where a usable amount of energy can be redirected from
one location to another.
"""

from __future__ import annotations

from dataclasses import dataclass

from eta_measures.effects.base import Effect
from eta_measures.graph_ids import CommodityId, TargetId, parse_commodity, parse_target_id


@dataclass(frozen=True, slots=True, kw_only=True)
class RecoveryPotential(Effect):
    """Represent a recoverable source-to-sink coupling potential.

    Parameters
    ----------
    source_id:
        Identifier of the recovery source in the energy-system graph.
    sink_id:
        Identifier of the sink that can receive the recovered load.
    source_commodity:
        Commodity available at the recovery source.
    sink_commodity:
        Commodity delivered at the receiving sink after coupling.
    recoverable_load:
        Maximum recoverable load in the chosen engineering unit.
    coupling_efficiency:
        Effective efficiency of the recovery or conversion step.
    """

    source_id: TargetId
    sink_id: TargetId
    source_commodity: CommodityId
    sink_commodity: CommodityId
    recoverable_load: float
    coupling_efficiency: float

    def __post_init__(self) -> None:
        if isinstance(self.source_id, str):
            object.__setattr__(self, "source_id", parse_target_id(self.source_id))
        elif not isinstance(self.source_id, TargetId):
            raise TypeError("source_id must be a target-id string or a TargetId instance.")

        if isinstance(self.sink_id, str):
            object.__setattr__(self, "sink_id", parse_target_id(self.sink_id))
        elif not isinstance(self.sink_id, TargetId):
            raise TypeError("sink_id must be a target-id string or a TargetId instance.")

        allowed_source_kinds = {"unit", "sink", "net"}
        if self.source_id.kind not in allowed_source_kinds:
            raise ValueError(
                f"RecoveryPotential source_id must be one of {sorted(allowed_source_kinds)}, got {self.source_id.kind!r}."
            )

        allowed_sink_kinds = {"sink", "unit"}
        if self.sink_id.kind not in allowed_sink_kinds:
            raise ValueError(
                f"RecoveryPotential sink_id must be one of {sorted(allowed_sink_kinds)}, got {self.sink_id.kind!r}."
            )

        if isinstance(self.source_commodity, str):
            object.__setattr__(self, "source_commodity", parse_commodity(self.source_commodity))
        if isinstance(self.sink_commodity, str):
            object.__setattr__(self, "sink_commodity", parse_commodity(self.sink_commodity))

        if self.recoverable_load < 0.0:
            raise ValueError("recoverable_load must be non-negative.")
        if not (0.0 < self.coupling_efficiency <= 1.0):
            raise ValueError("coupling_efficiency must be within (0, 1].")

    def describe(self) -> dict[str, object]:
        """Return a solver-agnostic, JSON-like description of this effect."""

        return {
            "kind": "recovery_potential",
            "name": self.name,
            "source_id": str(self.source_id),
            "sink_id": str(self.sink_id),
            "source_commodity": self.source_commodity.value,
            "sink_commodity": self.sink_commodity.value,
            "recoverable_load": float(self.recoverable_load),
            "coupling_efficiency": float(self.coupling_efficiency),
            "notes": self.notes,
        }

    def delivered_load(self, *, implemented: bool) -> float:
        """Return the usable delivered load for quick numeric checks."""

        if not implemented:
            return 0.0
        return float(self.recoverable_load) * float(self.coupling_efficiency)
