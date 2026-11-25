import pytest

from eta_components.milp_component_library.environments import DryAir
from eta_components.milp_component_library.networks import AlternatingCurrent
from eta_components.milp_component_library.networks import CoolingFluid
from eta_components.milp_component_library.networks import HeatingFluid
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.units.equipment.operational import AirWaterHeatPump
from eta_components.milp_component_library.units.equipment.operational import HeatStorage
from eta_components.milp_component_library.units.equipment.operational import WaterWaterHeatPump
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleCoolingSink
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSink
from eta_components.milp_component_library.units.traders import SimpleSeller


def test_hp_air_water(sl_uc_fw_1_1_2):
    fw = sl_uc_fw_1_1_2
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    electrical_net = AlternatingCurrent("Electrical_net", {}, fw)
    ambient = DryAir("Outside", {"T_db": 273.15 + 20}, fw)
    hp = AirWaterHeatPump(
        "Air_water_HP",
        {"P_out_nom": 100, "eta": {(1, 1, 1): 3, (1, 1, 2): 4}, "pfr_plr_bpts": ((0, 0), (1, 1))},
        fw,
        heating_network=heating_net,
        electrical_network=electrical_net,
        ambient_environment=ambient,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=electrical_net)
    _ = SimpleHeatingSink("Heat_demand", {"P_in": {(1, 1, 1): -50, (1, 1, 2): -100}}, fw, heating_network=heating_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    p_heat_out = res.vars["Air_water_HP__p_heat_out"]
    p_el_in = res.vars["Air_water_HP__p_el_in"]
    assert p_heat_out.sel(year=1, period=1, time=1).item() == pytest.approx(50.0)
    assert p_heat_out.sel(year=1, period=1, time=2).item() == pytest.approx(100.0)
    assert p_el_in.sel(year=1, period=1, time=1).item() == pytest.approx(-50.0 / 3.0)
    assert p_el_in.sel(year=1, period=1, time=2).item() == pytest.approx(-100.0 / 4.0)


def test_hp_water_water(sl_uc_fw_1_1_2):
    fw = sl_uc_fw_1_1_2
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = AlternatingCurrent("Electrical_net", {}, fw)
    hp = WaterWaterHeatPump(
        "Water_water_HP",
        {"P_out_nom": 100, "eta": {(1, 1, 1): 3, (1, 1, 2): 4}, "pfr_plr_bpts": ((0, 0), (1, 1))},
        fw,
        heating_network=heating_net,
        cold_network=cooling_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=electrical_net)
    _ = SimpleHeatingSink("Heat_demand", {"P_in": {(1, 1, 1): -50, (1, 1, 2): -100}}, fw, heating_network=heating_net)
    _ = SimpleCoolingSink(
        "Cool_demand", {"P_in": {(1, 1, 1): 50 - 50 / 3, (1, 1, 2): 75}}, fw, cooling_network=cooling_net
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    p_cool_out = res.vars["Water_water_HP__p_cool_out"]
    assert p_cool_out.sel(year=1, period=1, time=1).item() == pytest.approx(-(50.0 - 50.0 / 3.0))
    assert p_cool_out.sel(year=1, period=1, time=2).item() == pytest.approx(-(100.0 - 100.0 / 4.0))


def test_hp_water_water_w_storage(sl_uc_fw_1_1_4):
    fw = sl_uc_fw_1_1_4
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = AlternatingCurrent("Electrical_net", {}, fw)
    hp = WaterWaterHeatPump(
        "Water_water_HP",
        {
            "P_out_nom": 100,
            "eta": {(1, 1, 1): 2, (1, 1, 2): 4, (1, 1, 3): 10, (1, 1, 4): 10},
            "pfr_plr_bpts": ((0.5, 0.5), (1, 1)),
        },
        fw,
        heating_network=heating_net,
        cold_network=cooling_net,
        electrical_network=electrical_net,
    )
    heat_storage = HeatStorage(
        "Heat_storage",
        {"E_nom": 200, "eta": 1, "loss": 0, "c_out_max": 1, "c_in_max": 1},
        fw,
        heating_network=heating_net,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=electrical_net)
    _ = SimpleHeatingSink(
        "Heat_demand",
        {"P_in": {(1, 1, 1): 0, (1, 1, 2): 0, (1, 1, 3): -100, (1, 1, 4): -100}},
        fw,
        heating_network=heating_net,
    )
    _ = SimpleCoolingSink(
        "Cool_demand",
        {"P_in": {(1, 1, 1): 50, (1, 1, 2): 75, (1, 1, 3): 0, (1, 1, 4): 0}},
        fw,
        cooling_network=cooling_net,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    is_op = res.vars["Water_water_HP__is_operating"]
    plr = res.vars["Water_water_HP__plr"]
    assert list(is_op.sel(year=1, period=1).values) == pytest.approx([1, 1, 0, 0])
    assert list(plr.sel(year=1, period=1).values) == pytest.approx([1, 1, 0, 0])

    e = res.vars["Heat_storage__e"]
    assert list(e.sel(year=1, period=1).values) == pytest.approx([0, 100, 200, 100])
