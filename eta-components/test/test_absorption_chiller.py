import pytest

from eta_components.milp_component_library.networks import CoolingFluid
from eta_components.milp_component_library.networks import HeatingFluid
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.units.equipment.operational import AbsorptionChiller
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleCoolingSink
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleHeatingSource
from eta_components.milp_component_library.units.equipment.sources_sinks import VariableHeatingSink


def test_compression_chiller_water_water(sl_uc_fw_1_1_2):
    fw = sl_uc_fw_1_1_2
    heating_net = HeatingFluid("Heating_net", {"T_hot": 273.15 + 60, "T_cold": 273.15 + 40, "rho": 998, "cp": 4190}, fw)
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    ab_chiller = AbsorptionChiller(
        "Absorption_chiller",
        {
            "P_out_nom": 100,
            "eta": {(1, 1, 1): 0.9, (1, 1, 2): 0.8},
            "pfr_plr_bpts": ((0.272, 0.2), (0.483, 0.6), (1, 1)),
        },
        fw,
        cooling_network=cooling_net,
        heating_network=heating_net,
    )
    _ = SimpleHeatingSource("Heat_supply", {"P_out": {(1, 1, 1): 100, (1, 1, 2): 200}}, fw, heating_network=heating_net)
    _ = VariableHeatingSink("Heat_buffer", {}, fw, heating_network=heating_net)
    _ = SimpleCoolingSink("Cool_consumer", {"P_in": {(1, 1, 1): 20, (1, 1, 2): 100}}, fw, cooling_network=cooling_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    p_cool_out = res.vars["Absorption_chiller__p_cool_out"]
    p_heat_in = res.vars["Absorption_chiller__p_heat_in"]
    plr = res.vars["Absorption_chiller__plr"]
    pfr = res.vars["Absorption_chiller__pfr"]

    assert p_cool_out.sel(year=1, period=1, time=1).item() == pytest.approx(-20.0)
    assert p_cool_out.sel(year=1, period=1, time=2).item() == pytest.approx(-100.0)
    assert p_heat_in.sel(year=1, period=1, time=1).item() == pytest.approx(-100.0 / 0.9 * 0.272)
    assert p_heat_in.sel(year=1, period=1, time=2).item() == pytest.approx(-100.0 / 0.8 * 1.0)
    assert plr.sel(year=1, period=1, time=1).item() == pytest.approx(0.2)
    assert pfr.sel(year=1, period=1, time=1).item() == pytest.approx(0.272)
    assert plr.sel(year=1, period=1, time=2).item() == pytest.approx(1.0)
