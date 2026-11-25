import pytest

from eta_components.milp_component_library.networks import Electrical
from eta_components.milp_component_library.objectives import StaticCost
from eta_components.milp_component_library.systems import BasicSystem
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleElectricitySink
from eta_components.milp_component_library.units.equipment.sources_sinks import SimpleElectricitySource
from eta_components.milp_component_library.units.traders import CapacityCostBuyer
from eta_components.milp_component_library.units.traders import SecuredDeliveryBuyer
from eta_components.milp_component_library.units.traders import SimpleBuyer
from eta_components.milp_component_library.units.traders import SimpleSeller


def test_capacity_price_seller():
    fw = BasicSystem(1, 1, 2, step_length=1)
    electrical_net = Electrical("Electrical_Network", {}, fw)

    seller = SimpleSeller(
        "Electricity_Supplier",
        {"unit_price": 4, "emissions_per_unit": 0, "capacity_price": 10},
        fw,
        network=electrical_net,
    )
    buyer = SimpleBuyer("Electricity_Buyer", {"unit_price": 3, "emissions_per_unit": 0}, fw, network=electrical_net)

    _ = SimpleElectricitySink(
        "Electricity_demand",
        {"P_in": {(1, 1, 1): -15, (1, 1, 2): 0}},
        fw,
        electrical_network=electrical_net,
    )
    _ = SimpleElectricitySource(
        "Electricity_feed_in",
        {"P_out": {(1, 1, 1): 0, (1, 1, 2): 7}},
        fw,
        electrical_network=electrical_net,
    )

    obj = StaticCost("objective", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    seller_amount = res.vars["Electricity_Supplier__amount"]
    assert seller_amount.sel(year=1, period=1, time=1).item() == pytest.approx(15.0)
    assert seller_amount.sel(year=1, period=1, time=2).item() == pytest.approx(0.0)

    assert (4.0 * seller_amount.sel(year=1, period=1, time=1)).item() == pytest.approx(60.0)
    assert (4.0 * seller_amount.sel(year=1, period=1, time=2)).item() == pytest.approx(0.0)

    seller_amount_max = res.vars["Electricity_Supplier__amount_max"]
    assert seller_amount_max.sel(year=1).item() == pytest.approx(15.0)
    assert (10.0 * seller_amount_max.sel(year=1)).item() == pytest.approx(150.0)

    buyer_amount = res.vars["Electricity_Buyer__amount"]
    assert buyer_amount.sel(year=1, period=1, time=1).item() == pytest.approx(0.0)
    assert buyer_amount.sel(year=1, period=1, time=2).item() == pytest.approx(-7.0)
    assert (3.0 * buyer_amount.sel(year=1, period=1, time=2)).item() == pytest.approx(-21.0)


def test_capacity_price_buyer():
    fw = BasicSystem(1, 1, 2, step_length=1)
    electrical_net = Electrical("Electrical_Network", {}, fw)

    buyer = CapacityCostBuyer("Electricity_Buyer", {"unit_price": 3, "capacity_price": 5}, fw, network=electrical_net)
    _ = SimpleElectricitySource(
        "Electricity_feed_in",
        {"P_out": {(1, 1, 1): 6, (1, 1, 2): 7}},
        fw,
        electrical_network=electrical_net,
    )

    obj = StaticCost("static_cost", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    amount = res.vars["Electricity_Buyer__amount"]
    assert amount.sel(year=1, period=1, time=1).item() == pytest.approx(-6.0)
    assert amount.sel(year=1, period=1, time=2).item() == pytest.approx(-7.0)
    assert (3.0 * amount.sel(year=1, period=1, time=1)).item() == pytest.approx(-18.0)
    assert (3.0 * amount.sel(year=1, period=1, time=2)).item() == pytest.approx(-21.0)

    amount_min = res.vars["Electricity_Buyer__amount_max"]
    assert amount_min.sel(year=1).item() == pytest.approx(-7.0)
    assert (5.0 * amount_min.sel(year=1)).item() == pytest.approx(-35.0)
    assert res.solve_info.objective_value == pytest.approx(-74.0)


def test_secured_delivery_buyer():
    fw = BasicSystem(1, 1, 2, step_length=1)
    electrical_net = Electrical("Electrical_Network", {}, fw)

    buyer = SecuredDeliveryBuyer(
        "Electricity_Buyer", {"unit_price": 3, "capacity_price": 5}, fw, network=electrical_net
    )
    _ = SimpleElectricitySource(
        "Electricity_feed_in",
        {"P_out": {(1, 1, 1): 6, (1, 1, 2): 7}},
        fw,
        electrical_network=electrical_net,
    )

    obj = StaticCost("static_cost", {"weights": 1}, fw)
    fw.set_objective(obj)
    res = fw.solve(solver="highs", options={"time_limit_s": 30})

    amount = res.vars["Electricity_Buyer__amount"]
    assert amount.sel(year=1, period=1, time=1).item() == pytest.approx(-6.0)
    assert amount.sel(year=1, period=1, time=2).item() == pytest.approx(-7.0)
    assert (3.0 * amount.sel(year=1, period=1, time=1)).item() == pytest.approx(-18.0)
    assert (3.0 * amount.sel(year=1, period=1, time=2)).item() == pytest.approx(-21.0)

    amount_max = res.vars["Electricity_Buyer__amount_max"]
    assert amount_max.sel(year=1).item() == pytest.approx(-6.0)
    assert (5.0 * amount_max.sel(year=1)).item() == pytest.approx(-30.0)
    assert res.solve_info.objective_value == pytest.approx(-69.0)
