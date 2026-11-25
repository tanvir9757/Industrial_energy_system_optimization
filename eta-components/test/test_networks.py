import pytest

from eta_components.milp_component_library.networks import Electrical
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.systems import BasicSystem
from eta_components.milp_component_library.units.equipment.sources_sinks import VariableHeatingSource
from eta_components.milp_component_library.units.traders import SimpleBuyer
from eta_components.milp_component_library.units.transmission_losses import TransmissionLoss


def test_transmission_loss():
    fw = BasicSystem(1, 1, 1)
    electrical_net = Electrical("electrical_net", {}, fw)

    buyer = SimpleBuyer("Heat_buyer", {"unit_price": 1}, fw, network=electrical_net)
    source = VariableHeatingSource(  # Bit of a hack, we don't have a variable electrical net yet
        "electricity_source",
        {"P_out_max": 10},
        fw,
        network=electrical_net,
    )
    loss = TransmissionLoss("electricity_loss", {"loss": 0.1}, fw, network=electrical_net)
    loss.add_unit(source, source.p_heat_out)

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})
    amount = res.vars["Heat_buyer__amount"]
    p_out = res.vars["electricity_source__P_out"]
    assert amount.sel(year=1, period=1, time=1).item() == pytest.approx(-9.0)
    assert p_out.sel(year=1, period=1, time=1).item() == pytest.approx(10.0)
