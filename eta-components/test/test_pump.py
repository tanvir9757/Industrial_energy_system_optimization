import pytest

from eta_components.milp_component_library.exceptions import InfeasibleProblemError
from eta_components.milp_component_library.networks import AlternatingCurrent
from eta_components.milp_component_library.networks import Gas
from eta_components.milp_component_library.networks import HeatingFluid
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.systems import BasicSystem
from eta_components.milp_component_library.units.equipment.operational import GasBoiler
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSink
from eta_components.milp_component_library.units.pumps import PumpInvestment
from eta_components.milp_component_library.units.pumps import PumpOperational
from eta_components.milp_component_library.units.traders import SimpleSeller


def test_pump(sl_uc_fw_1_1_1):
    system = BasicSystem(1, 1, 1, step_length=1, year_length=1)
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4.19, "rho": 998}, system
    )
    electrical_net = AlternatingCurrent("Electrical_Network", {}, system)
    gas_net = Gas("Gas_Network", {}, system)

    boiler = GasBoiler(
        "Gas_Boiler",
        {"P_out_nom": 1000, "eta": 1, "pfr_plr_bpts": ((0, 0), (1, 1))},
        system,
        heating_network=heating_net,
        gas_network=gas_net,
    )

    _ = SimpleSeller("Gas_Supplier", {"unit_price": 1}, system, network=gas_net)
    _ = SimpleSeller("Electricity_Supplier", {"unit_price": 1}, system, network=electrical_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -500}},
        system,
        heating_network=heating_net,
    )

    pump = PumpOperational(
        "boiler_pump",
        {"eta": 0.5, "volume_flow_max": 100, "delta_pressure": 2},
        system,
        thermal_network=heating_net,
        electrical_network=electrical_net,
    )
    pump.add_unit(boiler, boiler.p_heat_out)

    objective = StaticCost("Objective", {"weights": 1}, system)
    system.set_objective(objective)
    res = system.solve(solver="highs", options={"time_limit_s": 30})

    # Q = 500, delta_temp = 30, rho = 998, cp = 4190
    # m_flow = Q / (delta_temp * cp)
    # vol_flow = m_flow / rho
    # vol_flow = 0.003985696133715322 m3/s

    # P_hyd = vol_flow * delta_p = 2 * vol_flow
    # P_el = -1 * eta * P_hyd = vol_flow

    vf = res.vars["boiler_pump__volume_flow"]
    pel = res.vars["boiler_pump__p_el_in"]
    assert vf.sel(year=1, period=1, time=1).item() == pytest.approx(0.003985696133715322)
    assert pel.sel(year=1, period=1, time=1).item() == pytest.approx(-0.003985696133715322)


def test_pump_volume_flow_too_high(sl_uc_fw_1_1_1):
    system = BasicSystem(1, 1, 1, step_length=1, year_length=1)
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4.19, "rho": 998}, system
    )
    electrical_net = AlternatingCurrent("Electrical_Network", {}, system)
    gas_net = Gas("Gas_Network", {}, system)

    boiler = GasBoiler(
        "Gas_Boiler",
        {"P_out_nom": 1000, "eta": 1, "pfr_plr_bpts": ((0, 0), (1, 1))},
        system,
        heating_network=heating_net,
        gas_network=gas_net,
    )
    _ = GasBoiler(
        "Gas_Boiler_Inefficient",
        {"P_out_nom": 1000, "eta": 0.1, "pfr_plr_bpts": ((0, 0), (1, 1))},
        system,
        heating_network=heating_net,
        gas_network=gas_net,
    )

    _ = SimpleSeller("Gas_Supplier", {"unit_price": 1}, system, network=gas_net)
    _ = SimpleSeller("Electricity_Supplier", {"unit_price": 1}, system, network=electrical_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -1000}},
        system,
        heating_network=heating_net,
    )

    pump = PumpOperational(
        "boiler_pump",
        {"eta": 0.5, "volume_flow_max": 0.004, "delta_pressure": 2},
        system,
        thermal_network=heating_net,
        electrical_network=electrical_net,
    )
    pump.add_unit(boiler, boiler.p_heat_out)

    objective = StaticCost("Objective", {"weights": 1}, system)
    system.set_objective(objective)
    res = system.solve(solver="highs", options={"time_limit_s": 30})

    vf = res.vars["boiler_pump__volume_flow"]
    pel = res.vars["boiler_pump__p_el_in"]
    assert vf.sel(year=1, period=1, time=1).item() == pytest.approx(0.004)
    assert pel.sel(year=1, period=1, time=1).item() == pytest.approx(-0.004)


@pytest.mark.xfail(raises=InfeasibleProblemError)
def test_pump_volume_flow_non_negative(sl_uc_fw_1_1_1):
    system = BasicSystem(1, 1, 1, step_length=1, year_length=1)
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4.19, "rho": 998}, system
    )
    electrical_net = AlternatingCurrent("Electrical_Network", {}, system)
    gas_net = Gas("Gas_Network", {}, system)

    _ = GasBoiler(
        "Gas_Boiler",
        {"P_out_nom": 1000, "eta": 1, "pfr_plr_bpts": ((0, 0), (1, 1))},
        system,
        heating_network=heating_net,
        gas_network=gas_net,
    )

    _ = SimpleSeller("Gas_Supplier", {"unit_price": 1}, system, network=gas_net)
    _ = SimpleSeller("Electricity_Supplier", {"unit_price": 1}, system, network=electrical_net)
    sink = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -1000}},
        system,
        heating_network=heating_net,
    )

    pump = PumpOperational(
        "boiler_pump",
        {"eta": 0.5, "volume_flow_max": 1, "delta_pressure": 2},
        system,
        thermal_network=heating_net,
        electrical_network=electrical_net,
    )
    pump.add_unit(sink, sink.p_heat_in)
    # This results in the calculation of the volume flow by dividing the negative sink.p_heat_in by the positive
    # temperature delta (and other positive terms). This causes a negative volume flow, but which is constrained to be
    # positive, making the problem infeasible

    objective = StaticCost("Objective", {"weights": 1}, system)
    system.set_objective(objective)
    system.solve(solver="highs", options={"time_limit_s": 30})


def test_pump_investment(sl_uc_fw_1_1_1):
    system = BasicSystem(1, 1, 1, step_length=1, year_length=1)
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4.19, "rho": 998}, system
    )
    electrical_net = AlternatingCurrent("Electrical_Network", {}, system)
    gas_net = Gas("Gas_Network", {}, system)

    boiler = GasBoiler(
        "Gas_Boiler",
        {"P_out_nom": 1000, "eta": 1, "pfr_plr_bpts": ((0, 0), (1, 1))},
        system,
        heating_network=heating_net,
        gas_network=gas_net,
    )

    _ = SimpleSeller("Gas_Supplier", {"unit_price": 1}, system, network=gas_net)
    _ = SimpleSeller("Electricity_Supplier", {"unit_price": 1}, system, network=electrical_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -500}},
        system,
        heating_network=heating_net,
    )

    pump = PumpInvestment(
        "boiler_pump",
        {"eta": 0.5, "volume_flow_nom_support": (0, 0.003985696133715322, 1), "I_B": 2, "K": 0.6, "delta_pressure": 2},
        system,
        thermal_network=heating_net,
        electrical_network=electrical_net,
    )
    pump.add_unit(boiler, boiler.p_heat_out)

    objective = StaticCost("Objective", {"weights": 1}, system)
    system.set_objective(objective)
    res = system.solve(solver="highs", options={"time_limit_s": 30})

    # Q = 500, delta_temp = 30, rho = 998, cp = 4190
    # m_flow = Q / (delta_temp * cp)
    # vol_flow = m_flow / rho
    # vol_flow = 0.003985696133715322 m3/s

    # P_hyd = vol_flow * delta_p = 2 * vol_flow
    # P_el = -1 * eta * P_hyd = vol_flow

    # capital_cost = 0.0039**0.6 * 2 =

    vf = res.vars["boiler_pump__volume_flow"]
    pel = res.vars["boiler_pump__p_el_in"]
    assert vf.sel(year=1, period=1, time=1).item() == pytest.approx(0.003985696133715322)
    assert pel.sel(year=1, period=1, time=1).item() == pytest.approx(-0.003985696133715322)

    sel = res.vars["boiler_pump__support_sel"]
    support = [0.0, 0.003985696133715322, 1.0]
    chosen_vf_max = float((sel.values * support).sum())
    assert chosen_vf_max == pytest.approx(0.003985696133715322)
    I_B = 2.0
    K = 0.6
    assert (I_B * (chosen_vf_max**K)) == pytest.approx(0.0726662095460713)
