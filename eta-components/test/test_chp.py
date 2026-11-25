import pytest

from eta_components.milp_component_library.environments import DryAir
from eta_components.milp_component_library.networks import AlternatingCurrent
from eta_components.milp_component_library.networks import CoolingFluid
from eta_components.milp_component_library.networks import Gas
from eta_components.milp_component_library.networks import HeatingFluid
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.units.equipment.operational import AirWaterCompressionChiller
from eta_components.milp_component_library.units.equipment.operational.chp import Chp
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSink
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSource
from eta_components.milp_component_library.units.equipment.sources_sinks import VariableElectricalSink
from eta_components.milp_component_library.units.traders import SimpleBuyer
from eta_components.milp_component_library.units.traders import SimpleSeller


def test_one_time_step(sl_uc_fw_1_1_2):
    fw = sl_uc_fw_1_1_2
    heating_net = HeatingFluid("LT_Network", {"T_hot": 273.15 + 90, "T_cold": 273.15 + 50, "cp": 4190, "rho": 998}, fw)
    gas_net = Gas("Gas_Network", {}, fw)
    electrical_net = AlternatingCurrent("Electrical_Network", {}, fw)
    chp = Chp(
        "CHP1",
        {"P_out_nom": 900, "eta_th_exhaust": 0.6, "eta": 0.9, "pfr_plr_bpts": ((0, 0), (1, 1))},
        fw,
        exhaust_heat_network=heating_net,
        electrical_network=electrical_net,
        fuel_network=gas_net,
    )
    _ = SimpleHeatingSink(
        "Heat_Consumer", {"P_in": {(1, 1, 1): -600, (1, 1, 2): -300}}, fw, heating_network=heating_net
    )
    _ = SimpleSeller("Gas_Supplier", {"unit_price": 1, "emissions_per_unit": 0}, fw, network=gas_net)
    buffer = VariableElectricalSink("Buffer", {}, fw, electrical_network=electrical_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    is_op = res.vars["CHP1__is_operating"]
    p_el_out = res.vars["CHP1__p_el_out"]
    p_heat_out = res.vars["CHP1__p_heat_out"]
    buf = res.vars["Buffer__P_in"]

    assert is_op.sel(year=1, period=1, time=1).item() == pytest.approx(1.0)
    assert p_el_out.sel(year=1, period=1, time=1).item() == pytest.approx(300.0)
    assert p_heat_out.sel(year=1, period=1, time=1).item() == pytest.approx(600.0)
    assert buf.sel(year=1, period=1, time=1).item() == pytest.approx(-300.0)
    assert is_op.sel(year=1, period=1, time=2).item() == pytest.approx(1.0)
    assert p_el_out.sel(year=1, period=1, time=2).item() == pytest.approx(150.0)
    assert p_heat_out.sel(year=1, period=1, time=2).item() == pytest.approx(300.0)
    assert buf.sel(year=1, period=1, time=2).item() == pytest.approx(-150.0)


def test_chp_motor_heat(sl_uc_fw_1_1_4):
    fw = sl_uc_fw_1_1_4
    heating_net = HeatingFluid("HT_Network", {"T_hot": 273.15 + 90, "T_cold": 273.15 + 50, "cp": 4190, "rho": 998}, fw)
    cooling_net = CoolingFluid("CN_Network", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "cp": 4190, "rho": 998}, fw)
    gas_net = Gas("Gas_Network", {}, fw)
    electrical_net = AlternatingCurrent("Electrical_Network", {}, fw)
    ambient = DryAir("Outside", {"T_db": 273.15 + 20}, fw)
    chp = Chp(
        "CHP1",
        {
            "P_out_nom": 1020,
            "eta_th_exhaust": 0.6,
            "eta": 1.02,
            "pfr_plr_bpts": ((0.1, 0.1), (1, 1)),
            "eta_th_motor": 0.12,  # 120W
            "motor_heat_usability": 0.3,
        },
        fw,
        exhaust_heat_network=heating_net,
        waste_heat_network=heating_net,
        cooling_network=cooling_net,
        electrical_network=electrical_net,
        fuel_network=gas_net,
    )
    chiller = AirWaterCompressionChiller(
        "Air_water_chiller",
        {"P_out_nom": 100, "eta": 3, "pfr_plr_bpts": ((0, 0), (1, 1))},
        fw,
        cooling_network=cooling_net,
        electrical_network=electrical_net,
        ambient_environment=ambient,
    )
    _ = SimpleHeatingSink(
        "Heat_Consumer",
        {"P_in": {(1, 1, 1): -636, (1, 1, 2): -318, (1, 1, 3): 0, (1, 1, 4): 0}},
        fw,
        heating_network=heating_net,
    )
    _ = SimpleHeatingSource(
        "Heat_Source",
        {"P_out": {(1, 1, 1): 0, (1, 1, 2): 0, (1, 1, 3): 0, (1, 1, 4): 318}},
        fw,
        heating_network=heating_net,
    )
    _ = SimpleBuyer("Heat_Buyer", {"unit_price": 0, "emissions_per_unit": 0}, fw, network=heating_net)
    _ = SimpleSeller("Gas_Supplier", {"unit_price": 1, "emissions_per_unit": 0}, fw, network=gas_net)
    _ = VariableElectricalSink("Electrical_Buffer", {}, fw, electrical_network=electrical_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    is_op = res.vars["CHP1__is_operating"]
    p_el_out = res.vars["CHP1__p_el_out"]
    p_heat_out = res.vars["CHP1__p_heat_out"]
    p_waste = res.vars["CHP1__p_waste_heat_out"]
    p_cool_out = res.vars["Air_water_chiller__p_cool_out"]

    assert is_op.sel(year=1, period=1, time=1).item() == pytest.approx(1.0)
    assert p_el_out.sel(year=1, period=1, time=1).item() == pytest.approx(300.0)
    assert (p_heat_out.sel(year=1, period=1, time=1) + p_waste.sel(year=1, period=1, time=1)).item() == pytest.approx(
        636.0
    )
    assert p_cool_out.sel(year=1, period=1, time=1).item() == pytest.approx(-84.0)

    assert is_op.sel(year=1, period=1, time=2).item() == pytest.approx(1.0)
    assert p_el_out.sel(year=1, period=1, time=2).item() == pytest.approx(150.0)
    assert (p_heat_out.sel(year=1, period=1, time=2) + p_waste.sel(year=1, period=1, time=2)).item() == pytest.approx(
        318.0
    )
    assert p_cool_out.sel(year=1, period=1, time=2).item() == pytest.approx(-42.0)

    assert is_op.sel(year=1, period=1, time=3).item() == pytest.approx(0.0)
    assert p_el_out.sel(year=1, period=1, time=3).item() == pytest.approx(0.0)
    assert p_heat_out.sel(year=1, period=1, time=3).item() == pytest.approx(0.0)
    assert p_waste.sel(year=1, period=1, time=3).item() == pytest.approx(0.0)
    assert is_op.sel(year=1, period=1, time=4).item() == pytest.approx(0.0)
    assert p_el_out.sel(year=1, period=1, time=4).item() == pytest.approx(0.0)
    assert p_heat_out.sel(year=1, period=1, time=4).item() == pytest.approx(0.0)
    assert p_waste.sel(year=1, period=1, time=4).item() == pytest.approx(0.0)
