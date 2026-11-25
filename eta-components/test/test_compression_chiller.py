import pytest

from eta_components.milp_component_library.environments import DryAir
from eta_components.milp_component_library.networks import AlternatingCurrent
from eta_components.milp_component_library.networks import CoolingFluid
from eta_components.milp_component_library.networks import HeatingFluid
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.units.equipment.operational import AirWaterCompressionChiller
from eta_components.milp_component_library.units.equipment.operational import WaterWaterCompressionChiller
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleCoolingSink
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSink
from eta_components.milp_component_library.units.traders import SimpleSeller


def test_compression_chiller_air_water(sl_uc_fw_1_1_2):
    fw = sl_uc_fw_1_1_2
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = AlternatingCurrent("Electrical_net", {}, fw)
    ambient = DryAir("Outside", {"T_db": 273.15 + 20}, fw)
    hp = AirWaterCompressionChiller(
        "Air_water_chiller",
        {"P_out_nom": 100, "eta": {(1, 1, 1): 3, (1, 1, 2): 4}, "pfr_plr_bpts": ((0, 0), (1, 1))},
        fw,
        cooling_network=cooling_net,
        electrical_network=electrical_net,
        ambient_environment=ambient,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=electrical_net)
    _ = SimpleCoolingSink("Cold_demand", {"P_in": {(1, 1, 1): 50, (1, 1, 2): 100}}, fw, cooling_network=cooling_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    p_cool_out = res.vars["Air_water_chiller__p_cool_out"]
    p_el_in = res.vars["Air_water_chiller__p_el_in"]
    assert p_cool_out.sel(year=1, period=1, time=1).item() == pytest.approx(-50.0)
    assert p_cool_out.sel(year=1, period=1, time=2).item() == pytest.approx(-100.0)
    assert p_el_in.sel(year=1, period=1, time=1).item() == pytest.approx(-50.0 / 3.0)
    assert p_el_in.sel(year=1, period=1, time=2).item() == pytest.approx(-100.0 / 4.0)


def test_compression_chiller_water_water(sl_uc_fw_1_1_2):
    fw = sl_uc_fw_1_1_2
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = AlternatingCurrent("Electrical_net", {}, fw)
    hp = WaterWaterCompressionChiller(
        "Air_water_chiller",
        {"P_out_nom": 100, "eta": {(1, 1, 1): 3, (1, 1, 2): 4}, "pfr_plr_bpts": ((0, 0), (1, 1))},
        fw,
        cooling_network=cooling_net,
        electrical_network=electrical_net,
        hot_network=heating_net,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=electrical_net)
    _ = SimpleHeatingSink(
        "Heat_demand", {"P_in": {(1, 1, 1): -50 * 4 / 3, (1, 1, 2): -100 * 5 / 4}}, fw, heating_network=heating_net
    )
    _ = SimpleCoolingSink("Cool_demand", {"P_in": {(1, 1, 1): 50, (1, 1, 2): 100}}, fw, cooling_network=cooling_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    p_cool_out = res.vars["Air_water_chiller__p_cool_out"]
    p_el_in = res.vars["Air_water_chiller__p_el_in"]
    assert p_cool_out.sel(year=1, period=1, time=1).item() == pytest.approx(-50.0)
    assert p_cool_out.sel(year=1, period=1, time=2).item() == pytest.approx(-100.0)
    assert p_el_in.sel(year=1, period=1, time=1).item() == pytest.approx(-50.0 / 3.0)
    assert p_el_in.sel(year=1, period=1, time=2).item() == pytest.approx(-100.0 / 4.0)
