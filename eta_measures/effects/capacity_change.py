from __future__ import annotations

from dataclasses import dataclass

from eta_measures.effects.base import Effect
from eta_measures.graph_ids import CommodityId, TargetId, parse_commodity, parse_target_id


@dataclass(frozen=True, slots=True, kw_only=True)
class CapacityChange(Effect):
    """Change usable capacity on an existing unit or arc (solver-agnostic).

    In v1 we use relative mode only:
    cap_new = cap_base * (1 + delta_fraction)
    """

    # Graph attachment point where capacity is changed.
    target_id: TargetId
    # Affected medium/network commodity.
    commodity: CommodityId
    # Relative change vs baseline (e.g. 0.2 = +20%, -0.1 = -10%).
    delta_fraction: float
    # Reserved for future extensions; v1 supports relative mode only.
    mode: str = "relative"

    def __post_init__(self) -> None:
        # Normalize target_id from string form (e.g. "unit:comp_1") to TargetId.
        if isinstance(self.target_id, str):
            object.__setattr__(self, "target_id", parse_target_id(self.target_id))
        elif not isinstance(self.target_id, TargetId):
            raise TypeError("target_id must be a target-id string or a TargetId instance.")

        # Capacity changes are currently defined for unit/arc only.
        allowed_kinds = {"unit", "arc"}
        if self.target_id.kind not in allowed_kinds:
            raise ValueError(
                f"CapacityChange target_id must be one of {sorted(allowed_kinds)}, got {self.target_id.kind!r}."
            )

        # Normalize commodity from string form to CommodityId enum.
        if isinstance(self.commodity, str):
            object.__setattr__(self, "commodity", parse_commodity(self.commodity))

        # Keep semantics explicit and stable in v1.
        if self.mode != "relative":
            raise ValueError("mode must be 'relative' in v1.")

        # Prevent non-physical sign flip to negative capacities.
        if self.delta_fraction <= -1.0:
            raise ValueError("delta_fraction must be > -1.0 for relative mode.")

    def describe(self) -> dict[str, object]:
        """Return a JSON-like, solver-agnostic representation."""
        return {
            "kind": "capacity_change",
            "name": self.name,
            "target_id": str(self.target_id),
            "commodity": self.commodity.value,
            "delta_fraction": float(self.delta_fraction),
            "mode": self.mode,
            "notes": self.notes,
        }

    def apply_to_baseline_capacity(self, baseline_capacity: float, *, implemented: bool) -> float:
        """Numeric sanity helper (not solver coupling)."""
        capacity = float(baseline_capacity)
        if capacity < 0.0:
            raise ValueError(f"Baseline capacity must be >= 0, got {capacity!r}.")
        if not implemented:
            return capacity
        return capacity * (1.0 + float(self.delta_fraction))
