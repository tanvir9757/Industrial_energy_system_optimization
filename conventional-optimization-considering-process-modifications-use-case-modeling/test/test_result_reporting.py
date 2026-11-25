import eta_components.milp_component_library as mcl
import pytest
import xarray as xr

from use_case_repository_for_ses.result_reporting import print_result_breakdown, result_breakdown


@pytest.mark.parametrize("with_export", [False, True])
def test_breakdown_reconciles_weighted_discounted_npc_and_physical_emissions(with_export, capsys):
    system = mcl.systems.BasicSystem(n_years=2, n_periods=2, n_time_steps=2, step_length=0.5)
    electrical = mcl.networks.Electrical("el", {}, system)
    gas = mcl.networks.Gas("gas", {}, system)

    def yearly(first, second):
        return xr.DataArray([first, second], dims="year", coords={"year": [1, 2]})

    mcl.traders.SimpleSeller(
        "el_seller",
        {"unit_price": yearly(0.2, 0.3), "emissions_per_unit": yearly(0.4, 0.2)},
        system,
        network=electrical,
    )
    mcl.traders.SimpleSeller(
        "gas_seller",
        {"unit_price": yearly(0.1, 0.12), "emissions_per_unit": 0.3},
        system,
        network=gas,
    )
    dims, coords = system.get_operational_time_dims_coords()
    el_amount = xr.DataArray(
        [[[100, 100], [200, 200]], [[200, 200], [400, 400]]],
        dims=dims,
        coords=coords,
    )
    system.add_constraints("fixed_el", system.get_var("el_seller__amount") == el_amount)
    system.add_constraints("fixed_gas", system.get_var("gas_seller__amount") == 50)
    # These tests exercise objective accounting; balance the fixed boundary flows.
    mcl.sources_sinks.SimpleElectricitySink(
        "el_load",
        {"P_in": -el_amount + (10 if with_export else 0)},
        system,
        electrical_network=electrical,
    )
    gas_load = mcl.traders.SimpleBuyer("gas_load", {"unit_price": 0}, system, network=gas)
    system.add_constraints("fixed_gas_load", gas_load.amount == -50)
    if with_export:
        buyer = mcl.traders.SimpleBuyer("el_buyer", {"unit_price": 0.05}, system, network=electrical)
        system.add_constraints("fixed_export", buyer.amount == -10)
    investment = mcl.units.equipment.dimensioning.EnablingInvestment(
        "investment",
        {"investment_cost": 1234},
        system,
    )
    system.add_constraints("buy_investment", investment.is_bought == 1)
    system.set_objective(
        mcl.objectives.NetPresentCost(
            "npc",
            {
                "interest": 0.1,
                "weights": {(1, 1): 2, (1, 2): 3, (2, 1): 2, (2, 2): 3},
                "emission_cost": {1: 0.1, 2: 0.2},
            },
            system,
        )
    )
    results = system.solve(solver="highs")
    tables = result_breakdown(system)

    assert tables["capex"]["investment"].tolist() == pytest.approx([1234, 0])
    assert tables["opex"]["el_seller"].tolist() == pytest.approx([160 / 1.1, 480 / 1.1**2])
    assert tables["opex"]["gas_seller"].tolist() == pytest.approx([25 / 1.1, 30 / 1.1**2])
    assert tables["emissions"]["el_seller"].tolist() == pytest.approx([0.32, 0.32])
    assert tables["emissions"]["gas_seller"].tolist() == pytest.approx([0.075, 0.075])
    assert tables["emission_cost"]["el_seller"].tolist() == pytest.approx([32 / 1.1, 64 / 1.1**2])
    assert tables["emission_cost"]["gas_seller"].tolist() == pytest.approx([7.5 / 1.1, 15 / 1.1**2])
    if with_export:
        assert tables["opex"]["el_buyer"].tolist() == pytest.approx([-2.5 / 1.1, -2.5 / 1.1**2])
        assert tables["emissions"]["el_buyer"].sum() == 0
    npc = sum(tables[kind].sum().sum() for kind in ("capex", "opex", "emission_cost"))
    assert npc == pytest.approx(results.solve_info.objective_value, abs=1e-6)
    print_result_breakdown(system, results)
    output = capsys.readouterr().out
    assert "Total Net Present Cost:" in output
    assert "0.790000 tCO2" in output
    assert "Breakdown minus solver objective:" in output
