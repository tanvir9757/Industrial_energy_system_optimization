import pytest

from eta_components.milp_component_library.networks import CoolingFluid
from eta_components.milp_component_library.networks import HeatingFluid
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.units.equipment.operational import ColdStorage
from eta_components.milp_component_library.units.equipment.operational import HeatStorage
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleCoolingSink
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleCoolingSource
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSink
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSource
from eta_components.milp_component_library.units.traders import SimpleSeller


def test_storage_arbitrage(sl_uc_fw_1_1_2):
    fw = sl_uc_fw_1_1_2
    heating_net = HeatingFluid(
        "Heating_network", {"T_hot": 273.15 + 90, "T_cold": 273.15 + 50, "rho": 998, "cp": 4190}, fw
    )

    heat_storage = HeatStorage(
        "Heat_storage",
        {"E_nom": 10, "eta": 1, "loss": 0, "c_out_max": 1, "c_in_max": 1},
        fw,
        heating_network=heating_net,
    )

    _ = SimpleSeller(
        "Heat_seller",
        {"unit_price": {(1, 1, 1): 1, (1, 1, 2): 100}, "emissions_per_unit": 0},
        fw,
        network=heating_net,
    )
    _ = SimpleHeatingSink("Heat_consumer", {"P_in": {(1, 1, 1): 0, (1, 1, 2): -10}}, fw, heating_network=heating_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    p_in = res.vars["Heat_storage__p_heat_in"]
    p_out = res.vars["Heat_storage__p_heat_out"]
    assert p_in.sel(year=1, period=1, time=1).item() == pytest.approx(-10.0)
    assert p_in.sel(year=1, period=1, time=2).item() == pytest.approx(0.0)
    assert p_out.sel(year=1, period=1, time=1).item() == pytest.approx(0.0)
    assert p_out.sel(year=1, period=1, time=2).item() == pytest.approx(10.0)


def test_storage_loss(sl_uc_fw_1_1_4):
    fw = sl_uc_fw_1_1_4
    heating_net = HeatingFluid(
        "Heating_network", {"T_hot": 273.15 + 90, "T_cold": 273.15 + 50, "rho": 998, "cp": 4190}, fw
    )

    heat_storage = HeatStorage(
        "Heat_storage",
        {"E_nom": 1, "eta": 0.8, "loss": 0.1, "c_out_max": 1, "c_in_max": 1},
        fw,
        heating_network=heating_net,
    )

    _ = SimpleHeatingSource(
        "Heat_producer",
        {"P_out": {(1, 1, 1): 1, (1, 1, 2): 0, (1, 1, 3): 0, (1, 1, 4): 0}},
        fw,
        heating_network=heating_net,
    )
    _ = SimpleHeatingSink(
        "Heat_consumer",
        {"P_in": {(1, 1, 1): 0, (1, 1, 2): 0, (1, 1, 3): -324 / 625, (1, 1, 4): 0}},
        fw,
        heating_network=heating_net,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    e = res.vars["Heat_storage__e"]
    p_in = res.vars["Heat_storage__p_heat_in"]
    p_out = res.vars["Heat_storage__p_heat_out"]
    assert e.sel(year=1, period=1, time=1).item() == pytest.approx(0.0)
    assert p_in.sel(year=1, period=1, time=1).item() == pytest.approx(-1.0)
    assert e.sel(year=1, period=1, time=2).item() == pytest.approx(0.8)
    assert e.sel(year=1, period=1, time=3).item() == pytest.approx(0.72)
    assert p_out.sel(year=1, period=1, time=3).item() == pytest.approx(324.0 / 625.0)
    assert e.sel(year=1, period=1, time=4).item() == pytest.approx(0.0)


def test_cooling_storage_loss(sl_uc_fw_1_1_4):
    fw = sl_uc_fw_1_1_4
    cooling_net = CoolingFluid(
        "Cooling_network", {"T_hot": 273.15 + 90, "T_cold": 273.15 + 50, "rho": 998, "cp": 4190}, fw
    )

    cold_storage = ColdStorage(
        "Cold_storage",
        {"E_nom": -1, "eta": 0.8, "loss": 0.1, "c_out_max": 1, "c_in_max": 1},
        fw,
        cooling_network=cooling_net,
    )

    _ = SimpleCoolingSource(
        "Cold_producer",
        {"P_out": {(1, 1, 1): -1, (1, 1, 2): 0, (1, 1, 3): 0, (1, 1, 4): 0}},
        fw,
        cooling_network=cooling_net,
    )
    _ = SimpleCoolingSink(
        "Cold_consumer",
        {"P_in": {(1, 1, 1): 0, (1, 1, 2): 0, (1, 1, 3): 324 / 625, (1, 1, 4): 0}},
        fw,
        cooling_network=cooling_net,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    e = res.vars["Cold_storage__e"]
    p_in = res.vars["Cold_storage__p_cool_in"]
    p_out = res.vars["Cold_storage__p_cool_out"]
    assert e.sel(year=1, period=1, time=1).item() == pytest.approx(0.0)
    assert p_in.sel(year=1, period=1, time=1).item() == pytest.approx(1.0)
    assert e.sel(year=1, period=1, time=2).item() == pytest.approx(-0.8)
    assert e.sel(year=1, period=1, time=3).item() == pytest.approx(-0.72)
    assert p_out.sel(year=1, period=1, time=3).item() == pytest.approx(-(324.0 / 625.0))
    assert e.sel(year=1, period=1, time=4).item() == pytest.approx(0.0)
