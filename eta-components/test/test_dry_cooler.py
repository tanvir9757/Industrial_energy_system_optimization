import pytest

from eta_components.milp_component_library.environments import DryAir
from eta_components.milp_component_library.networks import CoolingFluid
from eta_components.milp_component_library.networks import Electrical
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.units.equipment.operational import DryCooler
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleCoolingSink
from eta_components.milp_component_library.units.traders import SimpleBuyer
from eta_components.milp_component_library.units.traders import SimpleSeller


def test_dry_cooler(sl_uc_fw_1_1_2):
    fw = sl_uc_fw_1_1_2
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = Electrical("Electrical_net", {}, fw)
    ambient = DryAir("Outside", {"T_db": 273.15 + 0}, fw)
    dry_cooler = DryCooler(
        "Dry_cooler",
        {"P_out_nom": 100, "eta": {(1, 1, 1): 30, (1, 1, 2): 25}, "pfr_plr_bpts": ((0.027, 0.3), (0.125, 0.5), (1, 1))},
        fw,
        cooling_network=cooling_net,
        electrical_network=electrical_net,
        ambient_environment=ambient,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=electrical_net)
    _ = SimpleCoolingSink("Cool_consumer", {"P_in": {(1, 1, 1): 100, (1, 1, 2): 30}}, fw, cooling_network=cooling_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    p_cool_out = res.vars["Dry_cooler__p_cool_out"]
    p_el_in = res.vars["Dry_cooler__p_el_in"]
    pfr = res.vars["Dry_cooler__pfr"]
    assert p_cool_out.sel(year=1, period=1, time=1).item() == pytest.approx(-100.0)
    assert p_cool_out.sel(year=1, period=1, time=2).item() == pytest.approx(-30.0)
    assert p_el_in.sel(year=1, period=1, time=1).item() == pytest.approx(-100.0 / 30.0)
    assert pfr.sel(year=1, period=1, time=2).item() == pytest.approx(0.027)
    assert p_el_in.sel(year=1, period=1, time=2).item() == pytest.approx(-100.0 / 25.0 * 0.027)


@pytest.mark.filterwarnings("ignore")
def test_dry_cooler_off_when_ambient_too_high(sl_uc_fw_1_1_2):
    fw = sl_uc_fw_1_1_2
    cooling_net = CoolingFluid("Cooling_net", {"T_hot": 273.15 + 30, "T_cold": 273.15 + 10, "rho": 998, "cp": 4190}, fw)
    electrical_net = Electrical("Electrical_net", {}, fw)
    ambient = DryAir("Outside", {"T_db": {(1, 1, 1): 273.15 + 0, (1, 1, 2): 273.15 + 25}}, fw)
    dry_cooler = DryCooler(
        "Dry_cooler",
        {"P_out_nom": 100, "eta": {(1, 1, 1): 30, (1, 1, 2): 25}, "pfr_plr_bpts": ((0.027, 0.3), (0.125, 0.5), (1, 1))},
        fw,
        cooling_network=cooling_net,
        electrical_network=electrical_net,
        ambient_environment=ambient,
    )
    _ = SimpleSeller("Electricity_seller", {"unit_price": 1, "emissions_per_unit": 1}, fw, network=electrical_net)
    # This is a bit of a hack, since buyers have a negative sign, just like cooling producers
    _ = SimpleBuyer("Cooling_seller", {"unit_price": -100000, "emissions_per_unit": 1}, fw, network=cooling_net)
    _ = SimpleCoolingSink("Cool_consumer", {"P_in": {(1, 1, 1): 100, (1, 1, 2): 30}}, fw, cooling_network=cooling_net)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})
    p_cool_out = res.vars["Dry_cooler__p_cool_out"]
    assert p_cool_out.sel(year=1, period=1, time=1).item() == pytest.approx(-100.0)
    # In the second time step, the ambient temperature is too high for operation
    assert p_cool_out.sel(year=1, period=1, time=2).item() == pytest.approx(0.0)
