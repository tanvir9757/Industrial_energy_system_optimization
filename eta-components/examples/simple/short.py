# Minimal Linopy-only example (dispatch with fixed demand).

from __future__ import annotations

import eta_components.milp_component_library as mcl

from eta_components.milp_component_library.units.base_unit import BaseStandaloneUnit


class DispatchGenerator(BaseStandaloneUnit):
    """Toy generator with linear marginal cost."""

    def __init__(self, name: str, data: dict, system: mcl.systems.BasicSystem, *, electrical_network: mcl.networks.Electrical):
        self._net = electrical_network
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

        mc = float(self.data.get("marginal_cost", 1.0))
        self.system.add_objective_term(f"{self.name}__opex", p * mc, kind="opex")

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


def main() -> None:
    # Create a system with one year, two periods, three time steps.
    sys = mcl.systems.BasicSystem(n_years=1, n_periods=2, n_time_steps=3, step_length=5 * 60)
    el = mcl.networks.Electrical("electrical", {}, sys)

    # Fixed demand profile: consumption is negative by convention.
    demand = {(1, 1, 1): -5, (1, 1, 2): -4, (1, 1, 3): -6, (1, 2, 1): -3, (1, 2, 2): -2, (1, 2, 3): -5}
    _ = mcl.sources_sinks.SimpleElectricitySink("demand", {"P_in": demand}, sys, electrical_network=el)

    _ = DispatchGenerator("gen", {"marginal_cost": 2.0}, sys, electrical_network=el)

    obj = mcl.objectives.StaticCost("cost", {"sense": "minimize", "weights": 1}, sys)
    sys.set_objective(obj)

    results = sys.solve(solver="highs")
    print(results.solve_info)
    print(results.vars)


if __name__ == "__main__":
    main()
