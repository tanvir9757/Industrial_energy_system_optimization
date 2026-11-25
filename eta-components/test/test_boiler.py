import pytest

from eta_components.milp_component_library.networks import Electrical, Gas, HeatingFluid
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.units.equipment.operational.boiler import ElectrodeBoiler, GasBoiler
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSink
from eta_components.milp_component_library.units.traders import SimpleSeller


def pwlf(plr, bpts):
    """
    Piecewise-linear f(plr) with breakpoints given as (pfr, plr).
    Linear interpolation between points
    """
    # bpts: list of (pfr, plr) in ascending plr
    bpts = sorted(bpts, key=lambda x: x[1])
    # exact ends
    if plr <= bpts[0][1]:
        return bpts[0][0]
    if plr >= bpts[-1][1]:
        return bpts[-1][0]

    # interpolate
    for (pfr1, plr1), (pfr2, plr2) in zip(bpts, bpts[1:]):
        if plr1 <= plr <= plr2:
            # linear interpolation
            w = (plr - plr1) / (plr2 - plr1)
            return pfr1 + w * (pfr2 -pfr1)
    raise RuntimeError("plr out of range")

def test_gas_boiler(sl_uc_fw_1_1_4):
    fw = sl_uc_fw_1_1_4
    heating_net = HeatingFluid(
        "Heating_Network", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 50, "cp": 4190, "rho": 998}, fw
    )
    gas_net = Gas("Gas_Network", {}, fw)

    boiler = GasBoiler(
        "Gas_Boiler",
        {"P_out_nom": 1000, "eta": 0.9, "pfr_plr_bpts": ((0.4, 0.2), (0.8, 0.7), (1, 1))},
        fw,
        heating_network=heating_net,
        gas_network=gas_net,
    )
    _ = SimpleSeller("Gas_Supplier", {"unit_price": 1, "emissions_per_unit": 0}, fw, network=gas_net)
    _ = SimpleHeatingSink(
        "Heat_Demand",
        {"P_in": {(1, 1, 1): -1000, (1, 1, 2): -700, (1, 1, 3): -200, (1, 1, 4): -450}},
        fw,
        heating_network=heating_net,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    p_gas_in = res.vars["Gas_Boiler__p_gas_in"]
    assert p_gas_in.sel(year=1, period=1, time=1).item() == pytest.approx(-1000 / 0.9)
    assert p_gas_in.sel(year=1, period=1, time=2).item() == pytest.approx(-1000 / 0.9 * 0.8)
    assert p_gas_in.sel(year=1, period=1, time=3).item() == pytest.approx(-1000 / 0.9 * 0.4)
    assert p_gas_in.sel(year=1, period=1, time=4).item() == pytest.approx(-1000 / 0.9 * 0.6)

    assert res.solve_info.objective_value == pytest.approx(3111.111111, rel=1e-6)


def test_electrode_boiler(sl_uc_fw_1_1_4):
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
    _ = SimpleSeller("Electricity_Supplier", {"unit_price": 1, "emissions_per_unit": 0}, fw, network=electrical_net)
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
    assert p_el_in.sel(year=1, period=1, time=2).item() == pytest.approx(-1000 / 0.9 * 0.8)
    assert p_el_in.sel(year=1, period=1, time=3).item() == pytest.approx(-1000 / 0.9 * 0.4)
    assert p_el_in.sel(year=1, period=1, time=4).item() == pytest.approx(-1000 / 0.9 * 0.6)
