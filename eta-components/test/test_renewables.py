import pytest

from eta_components.milp_component_library.environments import DryAir
from eta_components.milp_component_library.environments import SolarIrradiance
from eta_components.milp_component_library.networks import AlternatingCurrent
from eta_components.milp_component_library.networks import DirectCurrent
from eta_components.milp_component_library.networks import HeatingFluid
from eta_components.milp_component_library.networks import Hydrogen
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.systems import BasicSystem
from eta_components.milp_component_library.units.equipment.operational import Chp
from eta_components.milp_component_library.units.equipment.operational import Electrolyzer
from eta_components.milp_component_library.units.equipment.operational import Inverter
from eta_components.milp_component_library.units.equipment.operational import Photovoltaic
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleElectricitySink
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSink
from eta_components.milp_component_library.units.traders import SimpleBuyer
from eta_components.milp_component_library.units.traders import SimpleSeller


def test_photovoltaic():
    fw = BasicSystem(1, 1, 5)
    electrical_net = DirectCurrent("Electrical_net", {}, fw)
    solar = SolarIrradiance(
        "solar_irradiance",
        {"solar_irradiance": {(1, 1, 1): 1, (1, 1, 2): 2, (1, 1, 3): 0, (1, 1, 4): 1, (1, 1, 5): 0.5}},
        fw,
    )
    ambient = DryAir(
        "Outside",
        {
            "T_db": {
                (1, 1, 1): 273.15 + 25,
                (1, 1, 2): 273.15 + 25,
                (1, 1, 3): 273.15 + 25,
                (1, 1, 4): 273.15 + 5,
                (1, 1, 5): 273.15 + 45,
            }
        },
        fw,
    )
    pv = Photovoltaic(
        "pv",
        {"P_out_nom": 3, "T_coefficient": -0.0045, "T_module_st": 25 + 273.15, "solar_irradiance_st": 1},
        fw,
        electrical_network=electrical_net,
        ambient_environment=ambient,
        solar_irradiance=solar,
    )
    _ = SimpleBuyer("electricity_buyer", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=electrical_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    p_el_out = res.vars["pv__p_el_out"]
    assert p_el_out.sel(year=1, period=1, time=1).item() == pytest.approx(3.0)
    assert p_el_out.sel(year=1, period=1, time=2).item() == pytest.approx(6.0)
    assert p_el_out.sel(year=1, period=1, time=3).item() == pytest.approx(0.0)
    assert p_el_out.sel(year=1, period=1, time=4).item() == pytest.approx(3.27, rel=1e-6)
    assert p_el_out.sel(year=1, period=1, time=5).item() == pytest.approx(1.365, rel=1e-6)


def test_electrolyzer():
    fw = BasicSystem(1, 1, 2)
    electrical_net = AlternatingCurrent("electrical_net", {}, fw)
    hydrogen_net = Hydrogen("hydrogen_net", {}, fw)
    heat_net = HeatingFluid("heating_net", {"T_hot": 313.15, "T_cold": 293.15}, fw)
    electrolyzer = Electrolyzer(
        "electrolyzer",
        {"P_out_nom": 7, "eta": 0.7, "pfr_plr_bpts": ((0, 0), (1, 1)), "eta_waste_heat": 0.5},
        fw,
        electrical_network=electrical_net,
        hydrogen_network=hydrogen_net,
        waste_heat_network=heat_net,
    )
    chp = Chp(
        "hydrogen_chp",
        {"P_out_nom": 7, "eta": 1, "eta_th_exhaust": 0.5},
        fw,
        fuel_network=hydrogen_net,
        electrical_network=electrical_net,
        exhaust_heat_network=heat_net,
    )
    _ = SimpleHeatingSink("heat_demand", {"P_in": {(1, 1, 1): -5, (1, 1, 2): -1.5}}, fw, heating_network=heat_net)
    _ = SimpleSeller("electricity_seller", {"unit_price": 1}, fw, network=electrical_net)
    _ = SimpleBuyer("hydrogen_buyer", {"unit_price": 10}, fw, network=hydrogen_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    p_el_in = res.vars["electrolyzer__p_el_in"]
    p_h2_out = res.vars["electrolyzer__p_hydrogen_out"]
    p_wh = res.vars["electrolyzer__p_waste_heat_out"]
    assert p_el_in.sel(year=1, period=1, time=1).item() == pytest.approx(-10.0)
    assert p_el_in.sel(year=1, period=1, time=2).item() == pytest.approx(-10.0)
    assert p_h2_out.sel(year=1, period=1, time=1).item() == pytest.approx(7.0)
    assert p_h2_out.sel(year=1, period=1, time=2).item() == pytest.approx(7.0)
    assert p_wh.sel(year=1, period=1, time=1).item() == pytest.approx(1.5)
    assert p_wh.sel(year=1, period=1, time=2).item() == pytest.approx(1.5)

    p_fuel_in = res.vars["hydrogen_chp__p_gas_in"]
    p_el_out = res.vars["hydrogen_chp__p_el_out"]
    p_heat_out = res.vars["hydrogen_chp__p_heat_out"]
    assert p_fuel_in.sel(year=1, period=1, time=1).item() == pytest.approx(-7.0)
    assert p_fuel_in.sel(year=1, period=1, time=2).item() == pytest.approx(0.0)
    assert p_el_out.sel(year=1, period=1, time=1).item() == pytest.approx(3.5)
    assert p_el_out.sel(year=1, period=1, time=2).item() == pytest.approx(0.0)
    assert p_heat_out.sel(year=1, period=1, time=1).item() == pytest.approx(3.5)
    assert p_heat_out.sel(year=1, period=1, time=2).item() == pytest.approx(0.0)


def test_inverter():
    fw = BasicSystem(1, 1, 2)
    ac_net = AlternatingCurrent("ac_net", {}, fw)
    dc_net = DirectCurrent("dc_net", {}, fw)
    inverter = Inverter(
        "inverter",
        {"P_out_nom": 0.9, "eta": 0.9},
        fw,
        alternating_current_network=ac_net,
        direct_current_network=dc_net,
    )
    _ = SimpleSeller("dc_seller", {"unit_price": {(1, 1, 1): 1, (1, 1, 2): 100}}, fw, network=dc_net)
    _ = SimpleElectricitySink("ac_demand", {"P_in": {(1, 1, 1): -0.9, (1, 1, 2): 0}}, fw, electrical_network=ac_net)
    _ = SimpleSeller("ac_seller", {"unit_price": {(1, 1, 1): 100, (1, 1, 2): 1}}, fw, network=ac_net)
    _ = SimpleElectricitySink("dc_demand", {"P_in": {(1, 1, 1): 0, (1, 1, 2): -0.9}}, fw, electrical_network=dc_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    p_dc_in = res.vars["inverter__p_dc_in"]
    p_dc_out = res.vars["inverter__p_dc_out"]
    p_ac_in = res.vars["inverter__p_ac_in"]
    p_ac_out = res.vars["inverter__p_ac_out"]

    assert p_dc_in.sel(year=1, period=1, time=1).item() == pytest.approx(-1.0)
    assert p_dc_in.sel(year=1, period=1, time=2).item() == pytest.approx(0.0)
    assert p_ac_in.sel(year=1, period=1, time=1).item() == pytest.approx(0.0)
    assert p_ac_in.sel(year=1, period=1, time=2).item() == pytest.approx(-1.0)
    assert p_dc_out.sel(year=1, period=1, time=1).item() == pytest.approx(0.0)
    assert p_dc_out.sel(year=1, period=1, time=2).item() == pytest.approx(0.9)
    assert p_ac_out.sel(year=1, period=1, time=1).item() == pytest.approx(0.9)
    assert p_ac_out.sel(year=1, period=1, time=2).item() == pytest.approx(0.0)
