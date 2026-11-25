"""Heat-recovery demand-coupling composition effect.

This effect is used when a recovery potential and a demand-reduction measure
are selected together and a cataloged synergy says the recovered load can serve
the reduced demand path. It carries explicit model-builder metadata rather than
hard-coding solver equations in eta_measures.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from eta_measures.effects.base import Effect
from eta_measures.graph_ids import CommodityId, TargetId, parse_commodity, parse_target_id


@dataclass(frozen=True, slots=True, kw_only=True)
class HeatRecoveryDemandCoupling(Effect):
    """Represent a synergy between recovered heat and preheating demand.

    Parameters
    ----------
    source_id:
        Identifier of the recovery source.
    demand_sink_id:
        Sink whose external demand can be offset by recovered heat.
    source_commodity:
        Commodity available at the recovery source.
    demand_commodity:
        Commodity demanded by the preheating sink.
    recoverable_load:
        Maximum source load available before coupling efficiency is applied.
    coupling_efficiency:
        Effective conversion or transfer efficiency of the coupled path.
    demand_reduction_fraction:
        Fractional demand reduction represented by the paired demand effect.
    recovery_effect_name, demand_effect_name:
        Names of the already-emitted effects this composition metadata links.
    participating_measures:
        Measure class names that created the synergy.
    strategy:
        Stable identifier for downstream model-builder dispatch.
    """

    source_id: TargetId
    demand_sink_id: TargetId
    source_commodity: CommodityId
    demand_commodity: CommodityId
    recoverable_load: float
    coupling_efficiency: float
    demand_reduction_fraction: float
    recovery_effect_name: str
    demand_effect_name: str
    participating_measures: tuple[str, ...] = field(default_factory=tuple)
    strategy: str = "recovered_heat_offsets_preheat_demand"

    def __post_init__(self) -> None:
        if isinstance(self.source_id, str):
            object.__setattr__(self, "source_id", parse_target_id(self.source_id))
        elif not isinstance(self.source_id, TargetId):
            raise TypeError("source_id must be a target-id string or a TargetId instance.")

        if isinstance(self.demand_sink_id, str):
            object.__setattr__(self, "demand_sink_id", parse_target_id(self.demand_sink_id))
        elif not isinstance(self.demand_sink_id, TargetId):
            raise TypeError("demand_sink_id must be a target-id string or a TargetId instance.")

        allowed_source_kinds = {"unit", "sink", "net"}
        if self.source_id.kind not in allowed_source_kinds:
            raise ValueError(
                "HeatRecoveryDemandCoupling source_id must be one of "
                f"{sorted(allowed_source_kinds)}, got {self.source_id.kind!r}."
            )
        if self.demand_sink_id.kind != "sink":
            raise ValueError(
                f"HeatRecoveryDemandCoupling demand_sink_id must be a sink target, got {self.demand_sink_id.kind!r}."
            )

        if isinstance(self.source_commodity, str):
            object.__setattr__(self, "source_commodity", parse_commodity(self.source_commodity))
        if isinstance(self.demand_commodity, str):
            object.__setattr__(self, "demand_commodity", parse_commodity(self.demand_commodity))

        if self.recoverable_load < 0.0:
            raise ValueError("recoverable_load must be non-negative.")
        if not (0.0 < self.coupling_efficiency <= 1.0):
            raise ValueError("coupling_efficiency must be within (0, 1].")
        if not (0.0 <= self.demand_reduction_fraction <= 1.0):
            raise ValueError("demand_reduction_fraction must be within [0, 1].")
        if not self.recovery_effect_name.strip():
            raise ValueError("recovery_effect_name must not be blank.")
        if not self.demand_effect_name.strip():
            raise ValueError("demand_effect_name must not be blank.")
        if not self.strategy.strip():
            raise ValueError("strategy must not be blank.")

    def describe(self) -> dict[str, object]:
        """Return a solver-agnostic, JSON-like description of this composition."""

        return {
            "kind": "heat_recovery_demand_coupling",
            "name": self.name,
            "source_id": str(self.source_id),
            "demand_sink_id": str(self.demand_sink_id),
            "source_commodity": self.source_commodity.value,
            "demand_commodity": self.demand_commodity.value,
            "recoverable_load": float(self.recoverable_load),
            "coupling_efficiency": float(self.coupling_efficiency),
            "demand_reduction_fraction": float(self.demand_reduction_fraction),
            "recovery_effect_name": self.recovery_effect_name,
            "demand_effect_name": self.demand_effect_name,
            "participating_measures": list(self.participating_measures),
            "strategy": self.strategy,
            "notes": self.notes,
        }

    def delivered_load(self, *, implemented: bool) -> float:
        """Return the usable recovered load represented by this coupling."""

        if not implemented:
            return 0.0
        return float(self.recoverable_load) * float(self.coupling_efficiency)
