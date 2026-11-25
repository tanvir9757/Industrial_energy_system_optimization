from __future__ import annotations

import pytest

from compat.eta_incerto.variants.scenario_non_anticipativity import build


def test_non_anticipativity_contract(solver_name: str) -> None:
    toy = build()
    sys = toy.system
    x = toy.x

    # Scenario-specific minimum requirements.
    sys.add_constraints("req_s1", x.sel(scenario=1) >= 1)
    sys.add_constraints("req_s2", x.sel(scenario=2) >= 2)

    # Enforce equality across scenarios for the whole stage (only one time step here).
    sys.add_non_anticipativity(x, {"time_max": 1}, name="na_x", anchor="scenario0")

    # Minimize total x (sum across all dims).
    sys.set_backend_objective(x.sum(), sense="min")
    res = sys.solve(solver=solver_name, options={"time_limit_s": 30})

    assert res.vars["x"].sel(scenario=1, year=1, period=1, time=1).item() == pytest.approx(2.0)
    assert res.vars["x"].sel(scenario=2, year=1, period=1, time=1).item() == pytest.approx(2.0)
