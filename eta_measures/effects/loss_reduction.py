from __future__ import annotations

from dataclasses import dataclass

from eta_measures.effects.base import Effect
from eta_measures.graph_ids import CommodityId, TargetId, parse_commodity, parse_target_id
from collections.abc import Iterable


@dataclass(frozen=True, slots=True, kw_only=True)
class LossReduction(Effect):
    """
    Reduce losses at a graph element without prescribing solver equations.

    The effect is interpreted relative to the baseline loss, e.g. for a baseline
    efficiency eta in (0, 1], the baseline loss is (1 - eta). A reduction_fraction
    of r means the remaining loss becomes (1 - eta) * (1 - r).

    Attributes
    ----------
    target_id:
        Identifier of the graph element in the *energy-system model* (e.g.
        arc id, net id, or unit id). The eta_measures package does not define the
        energy graph itself, so this stays a string.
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
        allowed_kinds = {"arc"}
        if self.target_id.kind not in allowed_kinds:
            raise ValueError(
                f"LossReduction target_id must be one of {sorted(allowed_kinds)}, got {self.target_id.kind!r}."
            )
        # Allow convenient construction from strings, but store the normalized enum.
        if isinstance(self.commodity, str):
            object.__setattr__(self, "commodity", parse_commodity(self.commodity))

        if not (0.0 <= self.reduction_fraction <= 1.0):
            raise ValueError("reduction_fraction must be within [0, 1].")

    def describe(self) -> dict[str, object]:
        """Return a solver-agnostic, JSON-like description of this effect."""
        return {
            "kind": "loss_reduction",
            "name": self.name,
            "target_id": str(self.target_id),
            "commodity": self.commodity.value,
            "reduction_fraction": float(self.reduction_fraction),
            "notes": self.notes,
        }

    def apply_to_baseline_efficiency(self, baseline: Iterable[float], *, implemented: bool) -> list[float]:
        """
        Apply the effect to baseline efficiencies η in (0, 1].

        This is only a numeric helper for sanity checks and notebook demos.
        If not implemented, the baseline efficiencies are returned unchanged.
        If implemented, the existing loss (1 - eta) is reduced by reduction_fraction.
        """
        reduction = float(self.reduction_fraction)
        result: list[float] = []

        for eta in baseline:
            eta = float(eta)
            if not (0.0 < eta <= 1.0):
                raise ValueError(f"Baseline efficiency eta must be in (0, 1], got {eta!r}.")

            if implemented:
                baseline_loss = 1.0 - eta
                new_loss = baseline_loss * (1.0 - reduction)
                eta = 1.0 - new_loss

            result.append(eta)

        return result
