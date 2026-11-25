"""Demonstrate ETA Measures -> ETA Components with a variable electricity load.

Run from use-case repository root (Git Bash):
  PYTHONPATH=.. poetry run python -m use_case_repository_for_ses.insulation_integration_demo

Uses a *synthetic* 2-year/3-step load with an idle period, not industrial data.
No modifications to joint_system.py or the CSV pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import eta_components.milp_component_library as mcl

from .insulation_integration import (
    ElectricityInsulationEffect,
    add_electricity_insulation,
    calculate_electricity_effect,
    make_savings_profile,
)

EXAMPLE_FILE = Path(__file__).resolve().parents[2] / "eta_measures" / "examples" / "insulation_parameters.json"
TARGET_ID = "furnace_electricity"
EFFICIENCY = 0.9  # Synthetic electrical-to-useful-heat efficiency.
OPERATING_HOURS_PER_STEP = 2_000  # Three representative steps = 6,000 h/year.
PRICE_EUR_PER_KWH = 0.30
N_YEARS = 2
# Representative load: full load, partial load, idle; same each year.
LOAD_W = [5_000.0, 1_000.0, 0.0]


@dataclass(frozen=True)
class ScenarioSummary:
    status: str
    objective_eur: float
    selected: bool
    purchases_w: dict[tuple[int, int, int], float]


def load_furnace_case() -> dict:
    with EXAMPLE_FILE.open(encoding="utf-8") as source:
        cases = json.load(source)["cases"]
    matching = [case for case in cases if case.get("name") == "furnace_enclosure"]
    if len(matching) != 1:
        raise ValueError("Expected exactly one furnace_enclosure example")
    return matching[0]


def load_profile() -> dict[tuple[int, int, int], float]:
    return {(year, 1, step): load for year in range(1, N_YEARS + 1)
            for step, load in enumerate(LOAD_W, start=1)}


def solve_scenario(
    effect: ElectricityInsulationEffect, *, insulation_available: bool, verbose: bool = True,
) -> ScenarioSummary:
    demand = load_profile()
    system = mcl.systems.BasicSystem(
        n_years=N_YEARS, n_periods=1, n_time_steps=len(LOAD_W),
        step_length=OPERATING_HOURS_PER_STEP,
    )
    electricity = mcl.networks.Electrical("el_net", {}, system)
    mcl.traders.SimpleSeller("el_seller", {
        "unit_price": {point: PRICE_EUR_PER_KWH / 1000 for point in demand},
        "emissions_per_unit": {point: 0.0 for point in demand},
    }, system, network=electricity)
    # Exactly the same demand target ID and profile are passed to the bridge.
    mcl.sources_sinks.SimpleElectricitySink(
        TARGET_ID, {"P_in": {point: -watts for point, watts in demand.items()}},
        system, electrical_network=electricity,
    )
    if insulation_available:
        add_electricity_insulation(
            "furnace_insulation", effect, system,
            electrical_network=electricity, target_id=TARGET_ID, demand_w=demand,
        )
    system.set_objective(mcl.objectives.NetPresentValue("npc", {
        "interest": 0.03,
        "weights": {(year, 1): 1.0 for year in range(1, N_YEARS + 1)},
        "emission_cost": 0.0,
        "sense": "minimize",
    }, system))
    results = system.solve(solver="highs", options={"solver_options": {"mip_rel_gap": 1e-6}})
    solve_info = results.solve_info
    if solve_info.termination_condition != "optimal":
        raise RuntimeError(f"Optimization did not terminate optimally: {solve_info}")
    selected = False
    if insulation_available:
        binary = float(results.vars["furnace_insulation__is_bought"].values.item())
        if min(abs(binary), abs(binary - 1)) > 1e-5:
            raise AssertionError(f"Insulation decision is not binary: {binary}")
        selected = bool(round(binary))
    purchase_array = results.vars["el_seller__amount"]
    purchases = {(year, period, step): float(purchase_array.sel(year=year, period=period, time=step).item())
                 for year, period, step in demand}
    expected_savings = make_savings_profile(effect, target_id=TARGET_ID, demand_w=demand)
    for key, load in demand.items():
        expected_purchase = load - (expected_savings[key] if selected else 0.0)
        if not math.isclose(purchases[key], expected_purchase, abs_tol=1e-5, rel_tol=1e-7):
            raise AssertionError(
                f"Electrical balance failed at {key}: purchase={purchases[key]}, expected={expected_purchase}"
            )
    objective = float(solve_info.objective_value)
    if not math.isfinite(objective):
        raise AssertionError("Objective is not finite")
    summary = ScenarioSummary(
        status=solve_info.termination_condition,
        objective_eur=objective, selected=selected, purchases_w=purchases,
    )
    if verbose:
        print("\nScenario:", "insulation available" if insulation_available else "baseline")
        print("Solver termination:", summary.status)
        print("Objective (EUR):", round(summary.objective_eur, 2))
        print("Investment selected:", summary.selected)
        print("Year | Step | Demand (W) | Purchase (W) | Avoided (W)")
        for (year, period, step), load in sorted(demand.items()):
            purchase = purchases[(year, period, step)]
            print(f"{year:4d} | {step:4d} | {load:10.2f} | {purchase:12.2f} | {load - purchase:11.2f}")
    return summary


def main() -> None:
    effect = calculate_electricity_effect(
        load_furnace_case(), target_id=TARGET_ID, conversion_efficiency=EFFICIENCY,
    )
    print("ETA Measures thermal saving (W):", round(effect.heat_saving_w, 3))
    print("Potential avoided electrical power (W):", round(effect.avoided_electricity_w, 3))
    print("Investment cost (EUR):", round(effect.investment_cost_eur, 2))
    print("Assumptions: 90% efficiency; synthetic full/partial/idle load; no industrial validation.")
    baseline = solve_scenario(effect, insulation_available=False)
    retrofit = solve_scenario(effect, insulation_available=True)
    print("\nObjective reduction (EUR):", round(baseline.objective_eur - retrofit.objective_eur, 2))
    print("Selected:", retrofit.selected)
    print("Verified: both solves optimal; all period balances checked.")


if __name__ == "__main__":
    main()
