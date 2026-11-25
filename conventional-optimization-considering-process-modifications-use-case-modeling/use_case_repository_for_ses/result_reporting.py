"""Numerical decomposition of the solved systems' NPC and operational emissions."""

from typing import Any

import pandas as pd
import xarray as xr


def result_breakdown(system: Any) -> dict[str, pd.DataFrame]:
    """Evaluate the actual objective terms, preserving investment interpolation.

    This intentionally uses eta-components' term registry and NPC transformations:
    capex is counted once, opex and CO2 costs are weighted and discounted, and
    physical emissions are weighted but never discounted. Call after solving.
    """
    objective = system.objective
    years = pd.Index(system.index.coords["year"].values, name="year")
    weights = objective.weights
    discount = objective._discount_da()
    tables = {kind: pd.DataFrame(index=years) for kind in ("capex", "opex", "emission_cost", "emissions")}

    def annual_values(expr: Any) -> pd.Series:
        values = getattr(expr, "solution", expr)
        if not isinstance(values, xr.DataArray):
            # Scalar one-time terms belong to the initial investment year.
            annual = pd.Series(0.0, index=years)
            annual.iloc[0] = float(values)
            return annual
        other_dims = [dim for dim in values.dims if dim != "year"]
        if other_dims:
            values = values.sum(dim=other_dims)
        if "year" not in values.dims:
            annual = pd.Series(0.0, index=years)
            annual.iloc[0] = float(values.item())
            return annual
        return values.to_series().reindex(years, fill_value=0.0)

    def weight_time(expr: Any) -> Any:
        dims = getattr(expr, "dims", ())
        if "year" in dims and "period" in dims:
            expr = expr * weights
        if "time" in dims:
            expr = expr * system.step_length
        return expr

    def discounted(expr: Any) -> Any:
        return expr * discount if "year" in getattr(expr, "dims", ()) else expr

    for kind in ("capex", "opex", "emissions"):
        for name, term in system._objective_terms[kind].items():
            component = name.removesuffix(f"__{kind}")
            expr = term["expr"] * float(term.get("weight", 1.0))
            if kind == "capex":
                tables[kind][component] = annual_values(expr)
            elif kind == "opex":
                tables[kind][component] = annual_values(discounted(weight_time(expr)))
            else:
                tables[kind][component] = annual_values(weight_time(expr)) / 1_000  # kg -> tCO2
                priced = objective._price_emissions(expr)
                tables["emission_cost"][component] = annual_values(discounted(weight_time(priced)))
    return tables


def print_result_breakdown(system: Any, results: Any) -> None:
    """Print contributions, annual detail, and reconciliation with the solver NPC."""
    tables = result_breakdown(system)

    def print_table(table: pd.DataFrame, decimals: int) -> None:
        display = table.copy()
        display["Total"] = display.sum(axis=1)
        display.loc["Total"] = display.sum(axis=0)
        print(display.to_string(float_format=lambda value: f"{value:,.{decimals}f}"))

    print("Net Present Cost breakdown over the planning horizon [EUR]:")
    print("Investments are counted once; energy and CO2 costs are discounted.")
    print("Negative cost contributions represent revenues/credits.")
    categories = {
        "capex": "Investments by component",
        "opex": "Discounted energy/operating costs by component",
        "emission_cost": "Discounted CO2 costs by source",
    }
    subtotals = {}
    for kind, label in categories.items():
        contributions = tables[kind].sum(axis=0)
        subtotals[kind] = float(contributions.sum())
        print(f"  {label}:")
        for component, value in contributions.items():
            print(f"    {component}: {value:,.2f} EUR")
        print(f"    Subtotal: {subtotals[kind]:,.2f} EUR")

    npc = sum(subtotals.values())
    print(f"Total Net Present Cost: {npc:,.2f} EUR")
    solver_npc = results.solve_info.objective_value
    if solver_npc is not None:
        print(f"Solver objective: {solver_npc:,.2f} EUR")
        print(f"Breakdown minus solver objective: {npc - solver_npc:.6f} EUR")

    print("Annual NPC contributions [EUR, discounted operating costs]:")
    annual_npc = pd.DataFrame(
        {
            label: tables[kind].sum(axis=1)
            for kind, label in {
                "capex": "Investments",
                "opex": "Energy/operation",
                "emission_cost": "CO2 costs",
            }.items()
        }
    )
    print_table(annual_npc, decimals=2)
    for kind in ("opex", "emission_cost"):
        print(f"Annual {categories[kind].lower()} [EUR]:")
        print_table(tables[kind], decimals=2)
    print("-------------------------------------")

    emissions = tables["emissions"]
    print("Operational CO2 emissions by source and year [tCO2, not discounted]:")
    print_table(emissions, decimals=6)
    print(f"Total operational CO2 emissions over the planning horizon: {emissions.sum().sum():,.6f} tCO2")
    print("Values include representative-period weights and time-step length.")
    print("Totals use unrounded values; displayed contributions may differ through rounding.")
    print("-------------------------------------")
