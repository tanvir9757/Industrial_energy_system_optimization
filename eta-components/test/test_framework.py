import pytest

from eta_components.milp_component_library.networks import Electrical
from eta_components.milp_component_library.networks import HeatingFluid
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.systems import BasicSystem
from eta_components.milp_component_library.units.equipment.operational import ElectrodeBoiler
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSink
from eta_components.milp_component_library.units.traders import SimpleSeller


def test_objective_weights():
    fw = BasicSystem(1, 2, 2)
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4190, "rho": 998}, fw
    )
    electrical_net = Electrical("Electrical_Network", {}, fw)

    _ = ElectrodeBoiler(
        "Electrode_Boiler",
        {"P_out_nom": 1000, "eta": 1, "pfr_plr_bpts": ((0, 0), (1, 1))},
        fw,
        heating_network=heating_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("Electricity_Supplier", {"unit_price": 1, "emissions_per_unit": 0}, fw, network=electrical_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -1000, (1, 1, 2): -700, (1, 2, 1): -500, (1, 2, 2): -300}},
        fw,
        heating_network=heating_net,
    )
    obj = StaticCost("objective", {"weights": {(1, 1): 0.6, (1, 2): 0.4}}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})
    assert res.solve_info.objective_value == pytest.approx(1340.0)


def test_objective_step_length():
    fw = BasicSystem(1, 2, 2, step_length=1.5)
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4190, "rho": 998}, fw
    )
    electrical_net = Electrical("Electrical_Network", {}, fw)

    _ = ElectrodeBoiler(
        "Electrode_Boiler",
        {"P_out_nom": 1000, "eta": 1, "pfr_plr_bpts": ((0, 0), (1, 1))},
        fw,
        heating_network=heating_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("Electricity_Supplier", {"unit_price": 1, "emissions_per_unit": 0}, fw, network=electrical_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -1000, (1, 1, 2): -700, (1, 2, 1): -500, (1, 2, 2): -300}},
        fw,
        heating_network=heating_net,
    )

    obj = StaticCost("objective", {"weights": {(1, 1): 0.6, (1, 2): 0.4}}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})
    assert res.solve_info.objective_value == pytest.approx(1340.0 * 1.5)


def test_framework_remove_unit():
    fw = BasicSystem(1, 1, 1, step_length=1)
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4190, "rho": 998}, fw
    )
    electrical_net = Electrical("Electrical_Network", {}, fw)

    _ = ElectrodeBoiler(
        "Electrode_Boiler_inefficient",
        {"P_out_nom": 1000, "eta": 0.5, "pfr_plr_bpts": ((0, 0), (1, 1))},
        fw,
        heating_network=heating_net,
        electrical_network=electrical_net,
    )
    electrode_boiler_efficient = ElectrodeBoiler(
        "Electrode_Boiler_efficient",
        {"P_out_nom": 1000, "eta": 1, "pfr_plr_bpts": ((0, 0), (1, 1))},
        fw,
        heating_network=heating_net,
        electrical_network=electrical_net,
    )
    _ = SimpleSeller("Electricity_Supplier", {"unit_price": 1, "emissions_per_unit": 0}, fw, network=electrical_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": -1000},
        fw,
        heating_network=heating_net,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})
    assert res.solve_info.objective_value == pytest.approx(1000.0)

    fw.unregister_unit(electrode_boiler_efficient)
    heating_net.unregister_unit(electrode_boiler_efficient)
    electrical_net.unregister_unit(electrode_boiler_efficient)
    res2 = fw.solve(solver="highs", options={"time_limit_s": 30})
    assert res2.solve_info.objective_value == pytest.approx(2000.0)


def test_framework_remove_trader():
    fw = BasicSystem(1, 1, 1)
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4190, "rho": 998}, fw
    )
    electrical_net = Electrical("Electrical_Network", {}, fw)

    _ = ElectrodeBoiler(
        "Electrode_Boiler",
        {"P_out_nom": 1000, "eta": 1, "pfr_plr_bpts": ((0, 0), (1, 1))},
        fw,
        heating_network=heating_net,
        electrical_network=electrical_net,
    )
    electricity_supplier_cheap = SimpleSeller(
        "electricity_supplier_cheap", {"unit_price": 1, "emissions_per_unit": 0}, fw, network=electrical_net
    )
    _ = SimpleSeller(
        "electricity_supplier_expensive", {"unit_price": 2, "emissions_per_unit": 0}, fw, network=electrical_net
    )
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": -1000},
        fw,
        heating_network=heating_net,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})
    assert res.solve_info.objective_value == pytest.approx(1000.0)

    electricity_supplier_cheap.unregister()
    res2 = fw.solve(solver="highs", options={"time_limit_s": 30})
    assert res2.solve_info.objective_value == pytest.approx(2000.0)
