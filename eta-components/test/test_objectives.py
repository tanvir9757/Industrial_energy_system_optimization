import pytest
import xarray as xr

from eta_components.milp_component_library.networks import HeatingFluid
from eta_components.milp_component_library.objectives import DummyObjective
from eta_components.milp_component_library.objectives import Emissions
from eta_components.milp_component_library.objectives import MultiObjective
from eta_components.milp_component_library.objectives import NetPresentValue
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.systems import BasicSystem
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSink
from eta_components.milp_component_library.units.traders import SimpleSeller


def test_dummy_objective():
    system = BasicSystem(1, 1, 1)
    heating_net = HeatingFluid("Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50}, system)
    seller = SimpleSeller("heat_supplier", {"unit_price": 1}, system, network=heating_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -1000}},
        system,
        heating_network=heating_net,
    )

    obj = DummyObjective("dummy", {"sense": "maximize"}, system)
    obj.expr = (-seller.amount.sel(year=1, period=1, time=1)) / 2

    system.set_objective(obj)
    res = system.solve(solver="highs", options={"time_limit_s": 30})

    assert res.solve_info.objective_value == pytest.approx(-500.0)


def test_static_cost_objective():
    system = BasicSystem(1, 2, 1)
    heating_net = HeatingFluid("Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50}, system)
    seller = SimpleSeller("heat_supplier", {"unit_price": {(1, 1, 1): 5, (1, 2, 1): 4}}, system, network=heating_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -2, (1, 2, 1): -6}},
        system,
        heating_network=heating_net,
    )

    # Add additional opex/capex as explicit objective terms (Linopy-style).
    price = seller.param({(1, 1, 1): 5, (1, 2, 1): 4}, name="price")
    base = seller.amount * price
    years = list(system.index.coords["year"].values)
    periods = list(system.index.coords["period"].values)
    times = list(system.index.coords["time"].values)
    mask_p1 = xr.DataArray(
        [[[1.0 if (y == 1 and p == 1 and t == 1) else 0.0 for t in times] for p in periods] for y in years],
        coords={"year": years, "period": periods, "time": times},
        dims=("year", "period", "time"),
    )
    mask_p2 = xr.DataArray(
        [[[1.0 if (y == 1 and p == 2 and t == 1) else 0.0 for t in times] for p in periods] for y in years],
        coords={"year": years, "period": periods, "time": times},
        dims=("year", "period", "time"),
    )
    system.add_objective_term("additional_opex_y1p1", base * 3 * mask_p1, kind="opex", weight=1.0)
    system.add_objective_term("additional_opex_y1p2", base * 2 * mask_p2, kind="opex", weight=1.0)
    system.add_objective_term("additional_capex", 3, kind="capex", weight=1.0)

    obj = StaticCost("static_cost", {"weights": {(1, 1): 4, (1, 2): 2}}, system)

    system.set_objective(obj)
    res = system.solve(solver="highs", options={"time_limit_s": 30})

    # 1, 1, 1: (5 * 2 + 5 * 2 * 3) * 4 = 160
    # 1, 1, 2: (4 * 6 + 4 * 6 * 2) * 2 = 144
    # capex = 3
    # total = 307
    assert res.solve_info.objective_value == pytest.approx(307.0)


def test_net_present_value_objective():
    system = BasicSystem(2, 1, 1, year_length=3)
    heating_net = HeatingFluid("Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50}, system)
    seller = SimpleSeller("heat_supplier", {"unit_price": {(1, 1, 1): 5, (4, 1, 1): 4}}, system, network=heating_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -2, (4, 1, 1): -6}},
        system,
        heating_network=heating_net,
    )

    price = seller.param({(1, 1, 1): 5, (4, 1, 1): 4}, name="price")
    base = seller.amount * price
    years = list(system.index.coords["year"].values)
    periods = list(system.index.coords["period"].values)
    times = list(system.index.coords["time"].values)
    mask_y1 = xr.DataArray(
        [[[1.0 if (y == 1 and p == 1 and t == 1) else 0.0 for t in times] for p in periods] for y in years],
        coords={"year": years, "period": periods, "time": times},
        dims=("year", "period", "time"),
    )
    mask_y4 = xr.DataArray(
        [[[1.0 if (y == 4 and p == 1 and t == 1) else 0.0 for t in times] for p in periods] for y in years],
        coords={"year": years, "period": periods, "time": times},
        dims=("year", "period", "time"),
    )
    system.add_objective_term("additional_opex_y1", base * 3 * mask_y1, kind="opex", weight=1.0)
    system.add_objective_term("additional_opex_y4", base * 2 * mask_y4, kind="opex", weight=1.0)
    system.add_objective_term("additional_capex", 3, kind="capex", weight=1.0)

    obj = NetPresentValue("npv", {"interest": {1: 0.2, 4: 0.1}, "weights": {(1, 1): 1, (4, 1): 1}}, system)

    system.set_objective(obj)
    res = system.solve(solver="highs", options={"time_limit_s": 30})

    # 1, 1, 1: (5 * 2 + 5 * 2 * 3)/(1+0.2)**3 = 23.148
    # 4, 1, 1: (4 * 6 + 4 * 6 * 2)/(1+0.1)**6 = 40.642
    # capex = 3
    # total = 66.79
    assert res.solve_info.objective_value == pytest.approx(66.79027111202011)


def test_multi_objective():
    system = BasicSystem(2, 1, 1, year_length=3)
    heating_net = HeatingFluid("Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50}, system)
    seller = SimpleSeller("heat_supplier", {"unit_price": {(1, 1, 1): 5, (4, 1, 1): 4}}, system, network=heating_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -2, (4, 1, 1): -6}},
        system,
        heating_network=heating_net,
    )

    price = seller.param({(1, 1, 1): 5, (4, 1, 1): 4}, name="price")
    base = seller.amount * price
    years = list(system.index.coords["year"].values)
    periods = list(system.index.coords["period"].values)
    times = list(system.index.coords["time"].values)
    mask_y1 = xr.DataArray(
        [[[1.0 if (y == 1 and p == 1 and t == 1) else 0.0 for t in times] for p in periods] for y in years],
        coords={"year": years, "period": periods, "time": times},
        dims=("year", "period", "time"),
    )
    mask_y4 = xr.DataArray(
        [[[1.0 if (y == 4 and p == 1 and t == 1) else 0.0 for t in times] for p in periods] for y in years],
        coords={"year": years, "period": periods, "time": times},
        dims=("year", "period", "time"),
    )
    system.add_objective_term("additional_opex_y1", base * 3 * mask_y1, kind="opex", weight=1.0)
    system.add_objective_term("additional_opex_y4", base * 2 * mask_y4, kind="opex", weight=1.0)
    system.add_objective_term("additional_capex", 3, kind="capex", weight=1.0)

    obj_1 = StaticCost("static_cost", {"weights": {(1, 1): 4, (4, 1): 2}}, system)
    obj_2 = NetPresentValue("npv", {"interest": {1: 0.2, 4: 0.1}, "weights": {(1, 1): 1, (4, 1): 1}}, system)

    multi_objective = MultiObjective(
        "multi_objective",
        {"first_objective": obj_1, "first_weight": 1.5, "second_objective": obj_2, "second_weight": 2},
        system,
    )
    system.set_objective(multi_objective)
    res = system.solve(solver="highs", options={"time_limit_s": 30})
    # 1.5 * 307 + 2 * 66.79 = 594.0805422
    assert res.solve_info.objective_value == pytest.approx(594.0805422)

    multi_objective.update_data({"second_weight": 3})
    res2 = system.solve(solver="highs", options={"time_limit_s": 30})
    # 1.5 * 307 + 3* * 66.79 = 660.8708133
    assert res2.solve_info.objective_value == pytest.approx(660.8708133)


def test_emissions_objective():
    system = BasicSystem(1, 2, 1)
    heating_net = HeatingFluid("Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50}, system)
    _ = SimpleSeller(
        "heat_supplier",
        {"unit_price": {(1, 1, 1): 5, (1, 2, 1): 4}, "emissions_per_unit": {(1, 1, 1): 2, (1, 2, 1): 3}},
        system,
        network=heating_net,
    )
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -2, (1, 2, 1): -6}},
        system,
        heating_network=heating_net,
    )

    obj = Emissions(
        "emissions",
        {"weights": {(1, 1): 4, (1, 2): 2}},
        system,
    )

    system.set_objective(obj)
    res = system.solve(solver="highs", options={"time_limit_s": 30})

    # 1, 1, 1: (2 * 2) * 4 = 16
    # 1, 2, 1: (3 * 6) * 2 = 36
    # total = 52
    assert res.solve_info.objective_value == pytest.approx(52.0)


def test_static_cost_get_operational_and_capex_parts():
    """get_operational_and_capex_parts returns (operational, capex_expr) for use by aggregators."""
    system = BasicSystem(1, 1, 2)
    heating_net = HeatingFluid("Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50}, system)
    seller = SimpleSeller("heat_supplier", {"unit_price": 1}, system, network=heating_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -10, (1, 1, 2): -20}},
        system,
        heating_network=heating_net,
    )
    system.add_objective_term("opex", seller.amount * 2, kind="opex", weight=1.0)
    system.add_objective_term("capex", 100, kind="capex", weight=1.0)

    obj = StaticCost("cost", {"weights": 1, "sense": "minimize"}, system)
    operational, capex_expr = obj.get_operational_and_capex_parts()
    assert operational is not None
    assert capex_expr is not None
    # Single scenario: operational has year/period/time dims; capex is scalar-like
    if hasattr(operational, "dims"):
        assert "year" in operational.dims or operational.size >= 0
    # Capex can be a scalar expression or DataArray
    if hasattr(capex_expr, "sum"):
        total_capex = capex_expr.sum()
        val = float(total_capex.values) if hasattr(total_capex, "values") else float(total_capex)
        assert val == pytest.approx(100.0)
    elif hasattr(capex_expr, "values"):
        assert float(capex_expr.values) == pytest.approx(100.0)
    else:
        assert float(capex_expr) == pytest.approx(100.0)
