import pytest

from eta_components.milp_component_library.exceptions import InvalidPwlfValuesError
from eta_components.milp_component_library.networks import Electrical
from eta_components.milp_component_library.networks import HeatingFluid
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.systems import BasicSystem
from eta_components.milp_component_library.units.equipment.operational import ElectrodeBoiler
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSink
from eta_components.milp_component_library.units.traders import SimpleSeller


def test_update_data(sl_uc_fw_1_1_4):
    fw = sl_uc_fw_1_1_4
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4190, "rho": 998}, fw
    )
    electrical_net = Electrical("Electrical_Network", {}, fw)

    boiler = ElectrodeBoiler(
        "Electrode_Boiler",
        {"P_out_nom": 1000, "eta": 0.9, "pfr_plr_bpts": ((0.4, 0.2), (0.8, 0.7), (1, 1))},
        fw,
        heating_network=heating_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("electricity_supplier", {"unit_price": 1, "emissions_per_unit": 0}, fw, network=electrical_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -1000, (1, 1, 2): -700, (1, 1, 3): -200, (1, 1, 4): -450}},
        fw,
        heating_network=heating_net,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})
    p_el_in = res.vars["Electrode_Boiler__p_el_in"]
    assert p_el_in.sel(year=1, period=1, time=1).item() == pytest.approx(-1000 / 0.9)

    boiler.update_data({"eta": 0.8})
    res2 = fw.solve(solver="highs", options={"time_limit_s": 30})
    p_el_in2 = res2.vars["Electrode_Boiler__p_el_in"]
    assert p_el_in2.sel(year=1, period=1, time=1).item() == pytest.approx(-1000 / 0.8)


def test_same_plr_pfr(sl_uc_fw_1_1_4):
    fw = sl_uc_fw_1_1_4
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4190, "rho": 998}, fw
    )
    electrical_net = Electrical("Electrical_Network", {}, fw)

    boiler = ElectrodeBoiler(
        "Electrode_Boiler",
        {"P_out_nom": 1000, "eta": 0.9, "pfr_plr_bpts": ((0.2, 0.2), (0.8, 0.8), (1, 1))},
        fw,
        heating_network=heating_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("electricity_supplier", {"unit_price": 1, "emissions_per_unit": 0}, fw, network=electrical_net)
    # This is a bit of a hack, since buyers have a negative sign, just like cooling producers
    heat_seller = SimpleSeller(
        "Heat_supplier", {"unit_price": 100000, "emissions_per_unit": 1}, fw, network=heating_net
    )
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -1000, (1, 1, 2): -700, (1, 1, 3): -200, (1, 1, 4): -100}},
        fw,
        heating_network=heating_net,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    # Identity PWL should not create pwl lambda/segment variables.
    assert "Electrode_Boiler__pwl_lambda" not in res.vars
    assert "Electrode_Boiler__pwl_seg" not in res.vars

    p_heat_out = res.vars["Electrode_Boiler__p_heat_out"]
    p_el_in = res.vars["Electrode_Boiler__p_el_in"]
    assert list(p_heat_out.sel(year=1, period=1).values) == pytest.approx((1000, 700, 200, 0))
    assert list(p_el_in.sel(year=1, period=1).values) == pytest.approx((-1000 / 0.9, -700 / 0.9, -200 / 0.9, 0))

    heat_amount = res.vars["Heat_supplier__amount"]
    assert list(heat_amount.sel(year=1, period=1).values) == pytest.approx((0, 0, 0, 100))


@pytest.mark.xfail(raises=InvalidPwlfValuesError)
def test_wrong_pfr_plr(sl_uc_fw_1_1_4):
    fw = sl_uc_fw_1_1_4
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4190, "rho": 998}, fw
    )
    electrical_net = Electrical("Electrical_Network", {}, fw)
    _ = ElectrodeBoiler(
        "Electrode_Boiler",
        {"P_out_nom": 1000, "eta": 0.9, "pfr_plr_bpts": ((0.4, 0.2), (0.9, 0.9))},
        fw,
        heating_network=heating_net,
        electrical_network=electrical_net,
    )


@pytest.mark.xfail(raises=InvalidPwlfValuesError)
def test_negative_pfr(sl_uc_fw_1_1_4):
    fw = sl_uc_fw_1_1_4
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4190, "rho": 998}, fw
    )
    electrical_net = Electrical("Electrical_Network", {}, fw)
    _ = ElectrodeBoiler(
        "Electrode_Boiler",
        {"P_out_nom": 1000, "eta": 0.9, "pfr_plr_bpts": ((-0.4, 0.2), (1, 1))},
        fw,
        heating_network=heating_net,
        electrical_network=electrical_net,
    )


def test_maintenance_cost(sl_uc_fw_1_1_4):
    system = BasicSystem(1, 1, 1)
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4190, "rho": 998}, system
    )
    electrical_net = Electrical("Electrical_Network", {}, system)

    boiler = ElectrodeBoiler(
        "Electrode_Boiler",
        {"P_out_nom": 1000, "eta": 0.9, "pfr_plr_bpts": ((0.4, 0.2), (0.8, 0.7), (1, 1)), "maintenance_cost": 10},
        system,
        heating_network=heating_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("electricity_supplier", {"unit_price": 1, "emissions_per_unit": 0}, system, network=electrical_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -1000}},
        system,
        heating_network=heating_net,
    )

    obj = StaticCost("objective", {"weights": 1}, system)
    system.set_objective(obj)
    system.solve(solver="highs", options={"time_limit_s": 30})

    assert float(boiler.annual_cost.sel(year=1).item()) == pytest.approx(10.0)
