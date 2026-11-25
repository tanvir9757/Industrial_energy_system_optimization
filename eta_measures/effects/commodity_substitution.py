from __future__ import annotations
from dataclasses import dataclass


from eta_measures.effects.base import Effect
from eta_measures.graph_ids import CommodityId, TargetId, parse_commodity, parse_target_id


@dataclass(frozen=True, slots=True, kw_only=True)
class CommoditySubstitution(Effect):
    """Substitute one commodity or supply concept at an existing unit or sink."""

    target_id: TargetId
    from_commodity: CommodityId
    to_commodity: CommodityId
    substitution_fraction: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.target_id, str):
            object.__setattr__(self, "target_id", parse_target_id(self.target_id))
        elif not isinstance(self.target_id, TargetId):
            raise TypeError("target_id must be a target-id string or a TargetId instance.")

        allowed_kinds = {"unit", "sink"}
        if self.target_id.kind not in allowed_kinds:
            raise ValueError(
                f"CommoditySubstitution target_id must be one of {sorted(allowed_kinds)}, got {self.target_id.kind!r}."
            )
        if isinstance(self.from_commodity, str):
            object.__setattr__(self, "from_commodity", parse_commodity(self.from_commodity))

        if isinstance(self.to_commodity, str):
            object.__setattr__(self, "to_commodity", parse_commodity(self.to_commodity))

        if not (0.0 <= self.substitution_fraction <= 1.0):
            raise ValueError("substitution_fraction must be within [0, 1].")

    def describe(self) -> dict[str, object]:
        """Return a JSON-like, solver-agnostic representation."""
        return {
            "kind": "commodity_substitution",
            "name": self.name,
            "target_id": str(self.target_id),
            "from_commodity": self.from_commodity.value,
            "to_commodity": self.to_commodity.value,
            "substitution_fraction": float(self.substitution_fraction),
            "notes": self.notes,
        }
