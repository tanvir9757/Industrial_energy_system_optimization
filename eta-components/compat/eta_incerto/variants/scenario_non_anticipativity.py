"""Scenario + non-anticipativity minimal variant (eta-incerto compatibility)."""

from __future__ import annotations

from dataclasses import dataclass

from eta_components.milp_component_library.systems import BasicSystem


@dataclass(frozen=True, slots=True)
class ScenarioToy:
    system: BasicSystem
    x: object


def build() -> ScenarioToy:
    """Build a tiny 2-scenario, 1-step model used to validate non-anticipativity semantics."""

    sys = BasicSystem(n_years=1, n_periods=1, n_time_steps=1, n_scenarios=2, backend="linopy")
    dims = ("scenario", "year", "period", "time")
    coords = {"scenario": [1, 2], "year": [1], "period": [1], "time": [1]}
    x = sys.add_variable("x", dims=dims, coords=coords, lower=0)
    return ScenarioToy(system=sys, x=x)
