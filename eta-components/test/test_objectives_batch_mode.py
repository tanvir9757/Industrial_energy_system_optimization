"""Tests for batch-mode objective construction (n_scenarios > 1).

Verifies that StaticCost, Emissions, and NetPresentValue correctly set a
backend objective and create __obj_per_scenario variables in batch mode,
and that non-batch mode is unaffected by the fix.
"""

from __future__ import annotations

import math

import pytest

from eta_components.milp_component_library.backends.protocol import OBJ_PER_SCENARIO_VAR
from eta_components.milp_component_library.networks import HeatingFluid
from eta_components.milp_component_library.backends.protocol import OBJ_PER_SCENARIO_VAR
from eta_components.milp_component_library.objectives import Emissions, NetPresentValue, StaticCost, TotalAnnualizedCost
from eta_components.milp_component_library.systems import BasicSystem
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSink
from eta_components.milp_component_library.units.traders import SimpleSeller

_NET_PARAMS = {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50}


def _build_system(*, n_scenarios: int | None = None, emissions: bool = False):
    """Build a minimal system with one seller and one heat sink.

    Returns (system, seller) so tests can inspect both.
    """
    system = BasicSystem(1, 1, 1, **({"n_scenarios": n_scenarios} if n_scenarios else {}))
    net = HeatingFluid("net", _NET_PARAMS, system)
    seller_data: dict = {"unit_price": 5}
    if emissions:
        seller_data["emissions_per_unit"] = 2
    seller = SimpleSeller("seller", seller_data, system, network=net)
    _ = SimpleHeatingSink("sink", {"P_in": {(1, 1, 1): -1000}}, system, heating_network=net)
    return system, seller


# ---------------------------------------------------------------------------
# 1. Regression guard: non-batch mode still produces correct objective
# ---------------------------------------------------------------------------
def test_static_cost_nonbatch_unchanged():
    system, seller = _build_system()
    price = seller.param(5, name="price")
    system.add_objective_term("opex", seller.amount * price, kind="opex", weight=1.0)
    system.add_objective_term("capex", 10, kind="capex", weight=1.0)

    obj = StaticCost("cost", {"weights": 1}, system)
    system.set_objective(obj)
    res = system.solve(solver="highs", options={"time_limit_s": 30})

    assert obj._is_constructed
    val = res.solve_info.objective_value
    assert math.isfinite(val)
    assert val != 0.0


# ---------------------------------------------------------------------------
# 2. Batch mode: StaticCost sets objective and creates __obj_per_scenario
# ---------------------------------------------------------------------------
def test_static_cost_batch_mode_sets_objective():
    system, seller = _build_system(n_scenarios=3)
    price = seller.param(5, name="price")
    system.add_objective_term("opex", seller.amount * price, kind="opex", weight=1.0)
    system.add_objective_term("capex", 10, kind="capex", weight=1.0)

    obj = StaticCost("cost", {"weights": 1}, system)
    system.set_objective(obj)
    obj.construct_objective()

    assert obj._is_constructed
    assert OBJ_PER_SCENARIO_VAR in system.backend_model.variables

    res = system.solve(solver="highs", options={"time_limit_s": 30})
    val = res.solve_info.objective_value
    assert math.isfinite(val)
    assert val != 0.0


# ---------------------------------------------------------------------------
# 3. Batch mode: Emissions sets objective and creates __obj_per_scenario
# ---------------------------------------------------------------------------
def test_emissions_batch_mode_sets_objective():
    system, _seller = _build_system(n_scenarios=3, emissions=True)

    obj = Emissions("emi", {"weights": 1}, system)
    system.set_objective(obj)
    obj.construct_objective()

    assert obj._is_constructed
    assert OBJ_PER_SCENARIO_VAR in system.backend_model.variables

    res = system.solve(solver="highs", options={"time_limit_s": 30})
    val = res.solve_info.objective_value
    assert math.isfinite(val)
    assert val != 0.0


# ---------------------------------------------------------------------------
# 4. Batch mode: NetPresentValue (inherits StaticCost) sets objective
# ---------------------------------------------------------------------------
def test_npv_batch_mode_sets_objective():
    system, seller = _build_system(n_scenarios=3)
    price = seller.param(5, name="price")
    system.add_objective_term("opex", seller.amount * price, kind="opex", weight=1.0)
    system.add_objective_term("capex", 10, kind="capex", weight=1.0)

    obj = NetPresentValue("npv", {"interest": {1: 0.1}, "weights": 1}, system)
    system.set_objective(obj)
    obj.construct_objective()

    assert obj._is_constructed
    assert OBJ_PER_SCENARIO_VAR in system.backend_model.variables

    res = system.solve(solver="highs", options={"time_limit_s": 30})
    val = res.solve_info.objective_value
    assert math.isfinite(val)
    assert val != 0.0


# ---------------------------------------------------------------------------
# 5. Non-batch mode must NOT create __obj_per_scenario
# ---------------------------------------------------------------------------
def test_static_cost_nonbatch_no_obj_per_scenario():
    system, seller = _build_system()
    price = seller.param(5, name="price")
    system.add_objective_term("opex", seller.amount * price, kind="opex", weight=1.0)

    obj = StaticCost("cost", {"weights": 1}, system)
    system.set_objective(obj)
    res = system.solve(solver="highs", options={"time_limit_s": 30})

    assert obj._is_constructed
    assert OBJ_PER_SCENARIO_VAR not in system.backend_model.variables
    assert math.isfinite(res.solve_info.objective_value)


def _build_multiyear_batch_system(*, n_years: int = 10, n_scenarios: int = 2):
    """Fixed demand per scenario; seller registers opex + emissions objective terms."""
    system = BasicSystem(n_years, 1, 1, n_scenarios=n_scenarios)
    net = HeatingFluid("net", _NET_PARAMS, system)
    seller = SimpleSeller(
        "seller",
        {"unit_price": 5.0, "emissions_per_unit": 1e-7},
        system,
        network=net,
    )
    scenarios = list(system.index.coords["scenario"].values)
    for scen in scenarios:
        for year in system.index.coords["year"].values:
            _ = SimpleHeatingSink(
                f"sink_s{scen}_y{year}",
                {"P_in": {(int(year), 1, 1): -1000}},
                system,
                heating_network=net,
            )
    return system, seller


def _solve_tac_per_scenario(*, n_years: int, n_scenarios: int = 2) -> list[float]:
    interest = 0.03
    emission_cost = 0.1
    system, _seller = _build_multiyear_batch_system(n_years=n_years, n_scenarios=n_scenarios)
    tac = TotalAnnualizedCost(
        "tac",
        {
            "weights": 1,
            "interest": interest,
            "emission_cost": emission_cost,
            "n_years": n_years,
        },
        system,
    )
    system.set_objective(tac)
    res = system.solve(solver="highs", options={"time_limit_s": 120})
    per_scen = res.vars[OBJ_PER_SCENARIO_VAR]
    return [float(per_scen.isel(scenario=i).values) for i in range(len(per_scen.coords["scenario"]))]


def test_tac_batch_multiyear_emissions_not_horizon_inflated():
    """Identical annual ops replicated over 10 years: per-scenario TAC ~ 1-year TAC, not 10x."""
    one_year = _solve_tac_per_scenario(n_years=1)
    ten_year = _solve_tac_per_scenario(n_years=10)
    assert len(one_year) == len(ten_year)
    for v1, v10 in zip(one_year, ten_year, strict=True):
        assert v10 == pytest.approx(v1, rel=0.05, abs=50.0)
        assert v10 < v1 * 3.0
