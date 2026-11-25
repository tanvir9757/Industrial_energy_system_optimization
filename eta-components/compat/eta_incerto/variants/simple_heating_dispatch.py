"""Minimal heating dispatch variant (eta-incerto compatibility).

This mirrors the public extension pattern shown in `examples/eta_research_factory_dispatch/eta_supply_net.py`,
but keeps it solver-light and deterministic.
"""

from __future__ import annotations

import eta_components.milp_component_library as mcl
from eta_components.milp_component_library.units.base_unit import BaseStandaloneUnit


class DispatchGenerator(BaseStandaloneUnit):
    """Toy heat generator with linear marginal cost (decision variable power)."""

    def __init__(self, name: str, data: dict, system: mcl.systems.BasicSystem, *, network: mcl.networks._BaseNetwork):
        self._net = network
        super().__init__(name, data, system)

    def build(self) -> None:
        idx = self.system.index
        p = self.system.add_variable(
            f"{self.name}__p",
            dims=("year", "period", "time"),
            coords={d: idx.coords[d].values for d in ("year", "period", "time")},
            lower=0,
        )
        self.vars["p"] = p
        self._net.register_unit(self, p, mcl.networks.PowerSign.POSITIVE)
        self.system.add_objective_term(
            f"{self.name}__opex",
            p * float(self.data.get("marginal_cost", 1.0)),
            kind="opex",
        )

    def unregister(self) -> None:
        self._net.unregister_unit(self)
        self.system.unregister_unit(self)

    @property
    def time_step_cost(self):
        return 0

    @property
    def annual_cost(self):
        return 0

    @property
    def onetime_cost(self):
        return 0

    @property
    def emissions(self):
        return 0


def build_system(*, step_length_s: float = 5 * 60) -> mcl.systems.BasicSystem:
    """Build the heating dispatch variant and return an unsolved system."""

    sys = mcl.systems.BasicSystem(n_years=1, n_periods=2, n_time_steps=24, step_length=step_length_s)
    red = mcl.networks.HeatingFluid("red_net", {"T_hot": 273.15 + 110, "T_cold": 273.15 + 70}, sys)

    # Fixed heat demand (negative by convention).
    demand = {(1, 1, t): -10.0 for t in range(1, 25)} | {(1, 2, t): -12.0 for t in range(1, 25)}
    _ = mcl.sources_sinks.SimpleHeatingSink("heat_demand", {"P_in": demand}, sys, heating_network=red)
    _ = DispatchGenerator("boiler_like", {"marginal_cost": 1.0}, sys, network=red)

    sys.set_objective(mcl.objectives.StaticCost("cost", {"weights": 1, "sense": "minimize"}, sys))
    return sys
