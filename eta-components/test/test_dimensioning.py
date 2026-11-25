import pytest

from eta_components.milp_component_library.exceptions import InfeasibleProblemError
from eta_components.milp_component_library.networks import CoolingFluid, Electrical, Gas, HeatingFluid
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.systems import BasicSystem
from eta_components.milp_component_library.units.equipment.dimensioning import CounterFlowHeatExchanger
from eta_components.milp_component_library.units.equipment.dimensioning.heat_pump import WaterWaterHeatPump
from eta_components.milp_component_library.units.equipment.dimensioning.storage import HeatStorage
from eta_components.milp_component_library.units.equipment.operational import GasBoiler
from eta_components.milp_component_library.units.equipment.sources_sinks import (
    SimpleCoolingSink,
    SimpleHeatingSink,
    SimpleHeatingSource,
    VariableCoolingSink,
)
from eta_components.milp_component_library.units.traders import SimpleSeller


def test_hp_dimensioning():
    fw = BasicSystem(1, 1, 2)
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = Electrical("Electrical_net", {}, fw)
    _ = WaterWaterHeatPump(
        "Water_water_HP",
        {
            "eta": {(1, 1, 1): 3, (1, 1, 2): 4},
            "plr_min": 0.2,
            "I_B": 100,
            "K": 0.5,
            "P_out_nom_support": (0, 50, 100, 200, 400),
        },
        fw,
        heating_network=heating_net,
        cold_network=cooling_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=electrical_net)
    _ = SimpleHeatingSink("Heat_demand", {"P_in": {(1, 1, 1): -50, (1, 1, 2): -250}}, fw, heating_network=heating_net)
    _ = SimpleCoolingSink(
        "Cool_demand", {"P_in": {(1, 1, 1): 50 - 50 / 3, (1, 1, 2): 187.5}}, fw, cooling_network=cooling_net
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve()

    assert res.vars["Water_water_HP__p_heat_out"].values.flatten().tolist() == pytest.approx((50, 250))
    assert res.vars["Water_water_HP__p_el_in"].values.flatten().tolist() == pytest.approx((-50 / 3, -250 / 4))
    assert res.vars["Water_water_HP__p_cool_out"].values.flatten().tolist() == pytest.approx(
        (-(50 - 50 / 3), -(250 - 250 / 4))
    )
    p_nom = float(res.vars["Water_water_HP__p_heat_out_nom"].sel(year=1).item())
    assert p_nom == pytest.approx(250)
    p1 = float(res.vars["Water_water_HP__p_heat_out"].sel(year=1, period=1, time=1).item())
    assert (p1 / p_nom) == pytest.approx(0.2)
    assert float(res.vars["Water_water_HP__onetime_cost"].sel(year=1).item()) == pytest.approx(
        49.35240796333875, rel=1e-6
    )


def test_buy_cheaper_hp():
    fw = BasicSystem(1, 1, 1)
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = Electrical("Electrical_net", {}, fw)
    _ = WaterWaterHeatPump(
        "Cheap_HP",
        {"eta": 3, "plr_min": 0.2, "I_B": 50, "K": 0.5, "P_out_nom_support": (50, 100, 200, 400)},
        fw,
        heating_network=heating_net,
        cold_network=cooling_net,
        electrical_network=electrical_net,
    )
    _ = WaterWaterHeatPump(
        "Expensive_HP",
        {"eta": 3, "plr_min": 0.2, "I_B": 100, "K": 0.6, "P_out_nom_support": (50, 100, 200, 400)},
        fw,
        heating_network=heating_net,
        cold_network=cooling_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 0, "emissions_per_unit": 1}, fw, network=electrical_net)
    _ = SimpleHeatingSink("Heat_demand", {"P_in": {(1, 1, 1): -250}}, fw, heating_network=heating_net)
    _ = VariableCoolingSink("Cool_buffer", {}, fw, cooling_network=cooling_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve()

    assert float(res.vars["Cheap_HP__is_bought"].sel(year=1).item()) == pytest.approx(1)
    assert float(res.vars["Expensive_HP__is_bought"].sel(year=1).item()) == pytest.approx(0)


@pytest.mark.xfail(raises=InfeasibleProblemError)
def test_hp_invalid_plr():
    fw = BasicSystem(1, 1, 2)
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = Electrical("Electrical_net", {}, fw)
    _ = WaterWaterHeatPump(
        "Water_water_HP",
        {"eta": 3, "plr_min": 0.2, "I_B": 100, "K": 0.5, "P_out_nom_support": (0, 400)},
        fw,
        heating_network=heating_net,
        cold_network=cooling_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=electrical_net)
    _ = SimpleHeatingSink("Heat_demand", {"P_in": {(1, 1, 1): -49, (1, 1, 2): -250}}, fw, heating_network=heating_net)
    _ = VariableCoolingSink("Cool_Buffer", {}, fw, cooling_network=cooling_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    fw.solve()


@pytest.mark.xfail(raises=InfeasibleProblemError)
def test_hp_p_nom_ub_too_low():
    fw = BasicSystem(1, 1, 1)
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = Electrical("Electrical_net", {}, fw)
    _ = WaterWaterHeatPump(
        "Water_water_HP",
        {"eta": 3, "plr_min": 0.2, "I_B": 100, "K": 0.5, "P_out_nom_support": (50, 400)},
        fw,
        heating_network=heating_net,
        cold_network=cooling_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=electrical_net)
    _ = SimpleHeatingSink("Heat_demand", {"P_in": {(1, 1, 1): -401}}, fw, heating_network=heating_net)
    _ = VariableCoolingSink("Cool_Buffer", {}, fw, cooling_network=cooling_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    fw.solve()


@pytest.mark.xfail(raises=InfeasibleProblemError)
def test_hp_p_nom_lb_too_low():
    fw = BasicSystem(1, 1, 1)
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = Electrical("Electrical_net", {}, fw)
    _ = WaterWaterHeatPump(
        "Water_water_HP",
        {"eta": 3, "plr_min": 0.2, "I_B": 100, "K": 0.5, "P_out_nom_support": (50, 400)},
        fw,
        heating_network=heating_net,
        cold_network=cooling_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=electrical_net)
    _ = SimpleHeatingSink("Heat_demand", {"P_in": {(1, 1, 1): -9}}, fw, heating_network=heating_net)
    _ = VariableCoolingSink("Cool_Buffer", {}, fw, cooling_network=cooling_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    fw.solve()


def test_storage_dimensioning():
    fw = BasicSystem(1, 1, 2)
    gas_net = Gas("Gas_Net", {}, fw)
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    _ = SimpleSeller("Gas_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=gas_net)
    _ = GasBoiler(
        "Gas_Boiler",
        {"P_out_nom": 100, "eta": {(1, 1, 1): 1, (1, 1, 2): 1}, "pfr_plr_bpts": ((0.2, 0.2), (1, 1))},
        fw,
        gas_network=gas_net,
        heating_network=heating_net,
    )
    _ = HeatStorage(
        "Heat_storage",
        {"eta": 1, "loss": 0, "c_out_max": 1, "c_in_max": 1, "I_B": 100, "K": 2, "E_nom_support": (50, 100, 200)},
        fw,
        heating_network=heating_net,
    )
    _ = SimpleHeatingSink(
        "Heat_demand",
        {"P_in": {(1, 1, 1): 0, (1, 1, 2): -200}},
        fw,
        heating_network=heating_net,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve()

    assert res.vars["Gas_Boiler__is_operating"].values.flatten().tolist() == pytest.approx([1, 1])
    assert res.vars["Gas_Boiler__plr"].values.flatten().tolist() == pytest.approx([1, 1])
    assert res.vars["Heat_storage__e"].values.flatten().tolist() == pytest.approx([0, 100])
    assert float(res.vars["Heat_storage__e_nom"].sel(year=1).item()) == pytest.approx(100)
    assert float(res.vars["Heat_storage__onetime_cost"].sel(year=1).item()) == pytest.approx(1.0)


def test_heat_exchanger_dimensioning():
    fw = BasicSystem(1, 1, 2)
    heating_net_ht = HeatingFluid("Heating_net_HT", {"T_hot": 273.15 + 120, "T_cold": 273.15 + 100}, fw)
    heating_net_lt = HeatingFluid("Heating_net_LT", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40}, fw)
    _ = CounterFlowHeatExchanger(
        "CF_HX",
        {"area_support": (2, 5, 10), "plr_min": 0.05, "heat_transfer_coefficient": 1, "I_B": 2, "K": 3},
        fw,
        hot_network=heating_net_ht,
        cold_network=heating_net_lt,
    )
    _ = SimpleHeatingSource(
        "Heat_Producer",
        {"P_out": {(1, 1, 1): 200, (1, 1, 2): 300}},
        fw,
        heating_network=heating_net_ht,
    )
    _ = SimpleHeatingSink(
        "Heat_demand",
        {"P_in": {(1, 1, 1): -200, (1, 1, 2): -300}},
        fw,
        heating_network=heating_net_lt,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve()

    assert res.vars["CF_HX__p_out"].values.flatten().tolist() == pytest.approx([200, 300])
    assert res.vars["CF_HX__p_in"].values.flatten().tolist() == pytest.approx([-200, -300])
    assert float(res.vars["CF_HX__area"].sel(year=1).item()) == pytest.approx(5)
    assert float(res.vars["CF_HX__onetime_cost"].sel(year=1).item()) == pytest.approx(250)


def test_hp_fixed_design_capacity():
    fw = BasicSystem(1, 1, 1)
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = Electrical("Electrical_net", {}, fw)
    _ = WaterWaterHeatPump(
        "Fixed_HP",
        {
            "eta": 3,
            "plr_min": 0.2,
            "I_B": 100,
            "K": 0.5,
            "P_out_nom_support": (50, 100, 200, 400),
            "fixed_p_out_nom": 250.0,
        },
        fw,
        heating_network=heating_net,
        cold_network=cooling_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 0, "emissions_per_unit": 1}, fw, network=electrical_net)
    _ = SimpleHeatingSink("Heat_demand", {"P_in": {(1, 1, 1): -250}}, fw, heating_network=heating_net)
    _ = VariableCoolingSink("Cool_buffer", {}, fw, cooling_network=cooling_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve()

    assert float(res.vars["Fixed_HP__p_heat_out_nom"].sel(year=1).item()) == pytest.approx(250.0)
    assert float(res.vars["Fixed_HP__is_bought"].sel(year=1).item()) == pytest.approx(1.0)


def test_storage_fixed_design_capacity():
    fw = BasicSystem(1, 1, 2)
    gas_net = Gas("Gas_Net", {}, fw)
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    _ = SimpleSeller("Gas_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=gas_net)
    _ = GasBoiler(
        "Gas_Boiler",
        {"P_out_nom": 100, "eta": {(1, 1, 1): 1, (1, 1, 2): 1}, "pfr_plr_bpts": ((0.2, 0.2), (1, 1))},
        fw,
        gas_network=gas_net,
        heating_network=heating_net,
    )
    _ = HeatStorage(
        "Heat_storage_fixed",
        {
            "eta": 1,
            "loss": 0,
            "c_out_max": 1,
            "c_in_max": 1,
            "I_B": 100,
            "K": 2,
            "E_nom_support": (50, 100, 200),
            "fixed_e_nom": 120.0,
        },
        fw,
        heating_network=heating_net,
    )
    _ = SimpleHeatingSink(
        "Heat_demand",
        {"P_in": {(1, 1, 1): 0, (1, 1, 2): -120}},
        fw,
        heating_network=heating_net,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve()

    assert float(res.vars["Heat_storage_fixed__e_nom"].sel(year=1).item()) == pytest.approx(120.0)
    assert float(res.vars["Heat_storage_fixed__is_bought"].sel(year=1).item()) == pytest.approx(1.0)


def test_heat_exchanger_fixed_area_enforced():
    fw = BasicSystem(1, 1, 1)
    heating_net_ht = HeatingFluid("Heating_net_HT", {"T_hot": 273.15 + 120, "T_cold": 273.15 + 100}, fw)
    heating_net_lt = HeatingFluid("Heating_net_LT", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40}, fw)
    _ = CounterFlowHeatExchanger(
        "CF_HX",
        {
            "area_support": (2, 5, 10),
            "heat_transfer_coefficient": 1,
            "I_B": 2,
            "K": 3,
            "fixed_area": 7,
        },
        fw,
        hot_network=heating_net_ht,
        cold_network=heating_net_lt,
    )
    _ = SimpleHeatingSource("Heat_Producer", {"P_out": {(1, 1, 1): 300}}, fw, heating_network=heating_net_ht)
    _ = SimpleHeatingSink("Heat_demand", {"P_in": {(1, 1, 1): -300}}, fw, heating_network=heating_net_lt)
    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve()
    assert float(res.vars["CF_HX__area"].sel(year=1).item()) == pytest.approx(7.0)


def test_fixed_value_outside_support_raises():
    fw = BasicSystem(1, 1, 1)
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = Electrical("Electrical_net", {}, fw)
    with pytest.raises(ValueError, match="outside support range"):
        _ = WaterWaterHeatPump(
            "Water_water_HP",
            {
                "eta": 3,
                "plr_min": 0.2,
                "I_B": 100,
                "K": 0.5,
                "P_out_nom_support": (50, 100, 200, 400),
                "fixed_p_out_nom": 500,
            },
            fw,
            heating_network=heating_net,
            cold_network=cooling_net,
            electrical_network=electrical_net,
        )
