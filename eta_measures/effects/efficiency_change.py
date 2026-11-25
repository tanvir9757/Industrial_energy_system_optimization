from __future__ import annotations

from dataclasses import dataclass

from eta_measures.effects.base import Effect
from eta_measures.graph_ids import CommodityId, TargetId, parse_commodity, parse_target_id


@dataclass(frozen=True, slots=True, kw_only=True)
class EfficiencyChange(Effect):
    """Change conversion/transfer efficiency on a unit or arc (solver-agnostic)."""

    target_id: TargetId
    commodity: CommodityId
    delta_fraction: float  # delta = change
    mode: str = "relative"  # change the efficiency as a percentage relative to baseline

    def __post_init__(self) -> None:
        if isinstance(self.target_id, str):
            object.__setattr__(self, "target_id", parse_target_id(self.target_id))
        elif not isinstance(self.target_id, TargetId):
            raise TypeError("target_id must be a target-id string or a TargetId instance.")

        allowed_kinds = {"unit", "arc"}
        if self.target_id.kind not in allowed_kinds:
            raise ValueError(
                f"EfficiencyChange target_id must be one of {sorted(allowed_kinds)}, got {self.target_id.kind!r}."
            )

        if isinstance(self.commodity, str):
            object.__setattr__(self, "commodity", parse_commodity(self.commodity))

        if self.mode != "relative":
            raise ValueError("mode must be 'relative' in v1.")

        if self.delta_fraction <= -1.0:
            raise ValueError("delta_fraction must be > -1.0 for relative mode.")

    def describe(self) -> dict[str, object]:
        """takes the attribute of the object and building a description dictionary"""
        return {
            "kind": "efficiency_change",
            "name": self.name,
            "target_id": str(self.target_id),
            "commodity": self.commodity.value,
            "delta_fraction": float(self.delta_fraction),
            "mode": self.mode,
            "notes": self.notes,
        }

    def apply_to_baseline_efficiency(self, baseline_eta: float, *, implemented: bool) -> float:
        eta = float(baseline_eta)
        if not (0.0 < eta <= 1.0):
            raise ValueError(f"Baseline efficiency eta must be in (0, 1], got {eta!r}).")
        if not implemented:
            return eta
        return eta * (1.0 + float(self.delta_fraction))
