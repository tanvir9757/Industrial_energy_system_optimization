import pytest

from eta_components.milp_component_library.networks import HeatingFluid
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.systems import BasicSystem
from eta_components.milp_component_library.units.equipment.operational import CounterFlowHeatExchanger
from eta_components.milp_component_library.units.equipment.operational.heat_exchanger import HeatTransfer
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSink
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSource


def test_counter_flow_hx(sl_uc_fw_1_1_2):
    fw = sl_uc_fw_1_1_2
    heating_net_ht = HeatingFluid(
        "Heating_net_HT", {"T_hot": 273.15 + 120, "T_cold": 273.15 + 70, "rho": 998, "cp": 4190}, fw
    )
    heating_net_lt = HeatingFluid(
        "Heating_net_LT", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw
    )
    counter_hx = CounterFlowHeatExchanger(
        "CC_HX",
        {"area": 10, "plr_min": 0.05, "heat_transfer_coefficient": 1},
        fw,
        hot_network=heating_net_ht,
        cold_network=heating_net_lt,
    )
    _ = SimpleHeatingSource(
        "Heat_Producer",
        {"P_out": {(1, 1, 1): 200, (1, 1, 2): 432.80851226668904}},
        fw,
        heating_network=heating_net_ht,
    )
    _ = SimpleHeatingSink(
        "Heat_demand",
        {"P_in": {(1, 1, 1): -200, (1, 1, 2): -432.80851226668904}},
        fw,
        heating_network=heating_net_lt,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    p_out = res.vars["CC_HX__p_out"]
    p_in = res.vars["CC_HX__p_in"]
    plr = res.vars["CC_HX__plr"]
    pfr = res.vars["CC_HX__pfr"]

    assert list(p_out.sel(year=1, period=1).values) == pytest.approx([200.0, 432.80851226668904])
    assert list(p_in.sel(year=1, period=1).values) == pytest.approx([-200.0, -432.80851226668904])
    assert list(plr.sel(year=1, period=1).values) == pytest.approx([0.46209812, 1.0], rel=1e-6)
    assert list(pfr.sel(year=1, period=1).values) == pytest.approx([0.46209812, 1.0], rel=1e-6)


def test_heat_transfer_hot_to_cold():
    fw = BasicSystem(1, 1, 1)
    heating_net_ht = HeatingFluid(
        "Heating_net_HT", {"T_hot": 273.15 + 120, "T_cold": 273.15 + 70, "rho": 998, "cp": 4190}, fw
    )
    heating_net_lt = HeatingFluid(
        "Heating_net_LT", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw
    )
    hx = HeatTransfer(
        "heat_transfer",
        {},
        fw,
        from_network=heating_net_ht,
        to_network=heating_net_lt,
    )
    _ = SimpleHeatingSource(
        "Heat_Producer",
        {"P_out": {(1, 1, 1): 200}},
        fw,
        heating_network=heating_net_ht,
    )
    _ = SimpleHeatingSink(
        "Heat_demand",
        {"P_in": {(1, 1, 1): -200}},
        fw,
        heating_network=heating_net_lt,
    )
    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})
    assert res.vars["heat_transfer__p_out"].sel(year=1, period=1, time=1).item() == pytest.approx(200.0)
    assert res.vars["heat_transfer__p_in"].sel(year=1, period=1, time=1).item() == pytest.approx(-200.0)


def test_heat_transfer_cold_to_hot():
    fw = BasicSystem(1, 1, 1)
    heating_net_ht = HeatingFluid(
        "Heating_net_HT", {"T_hot": 273.15 + 120, "T_cold": 273.15 + 70, "rho": 998, "cp": 4190}, fw
    )
    heating_net_lt = HeatingFluid(
        "Heating_net_LT", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw
    )
    hx = HeatTransfer(
        "heat_transfer",
        {},
        fw,
        from_network=heating_net_lt,
        to_network=heating_net_ht,
    )
    _ = SimpleHeatingSource(
        "Heat_Producer",
        {"P_out": {(1, 1, 1): 200}},
        fw,
        heating_network=heating_net_lt,
    )
    _ = SimpleHeatingSink(
        "Heat_demand",
        {"P_in": {(1, 1, 1): -200}},
        fw,
        heating_network=heating_net_ht,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})
    assert res.vars["heat_transfer__p_out"].sel(year=1, period=1, time=1).item() == pytest.approx(200.0)
    assert res.vars["heat_transfer__p_in"].sel(year=1, period=1, time=1).item() == pytest.approx(-200.0)
