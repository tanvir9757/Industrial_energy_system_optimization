"""Parameter-driven insulation evaluations; independent of CSVs and MILP solvers.

Usage:
  python -m eta_measures.effects.calculation.insulation examples/insulation_parameters.json

The input is a JSON object with a 'cases' list. Each case contains a 'type'
('pipe' or 'process'), baseline/improved heat-loss parameters, and the cost
parameters for the improved insulation installation. All energy and cost
assumptions must be explicit; this module never forecasts them.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from eta_measures.effects.calculation.insulation_pipe import (
    capex_pipe_insulation,
    heat_loss_per_length_pipe,
)
from eta_measures.model import ThermalInsulation
from eta_measures.effects.calculation.insulation_process import (
    capex_process_insulation,
    heat_loss_cube,
)


def _positive_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number.")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be finite and positive.")
    return number


def _nonnegative_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number.")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be finite and nonnegative.")
    return number


def evaluate_insulation(case: dict[str, Any]) -> dict[str, float | str]:
    """Calculate baseline/proposed heat loss, installation CAPEX and savings.

    Pipe heat-loss inputs/outputs are W/m; total values use pipe_length_m.
    Process heat loss is W; CAPEX represents a single insulated process unit.
    A positive saving means the proposed insulation reduces heat loss.
    """
    kind = case["type"]
    baseline = case["baseline"]
    improved = case["improved"]
    cost = case["cost_parameters"]
    # Compare the same physical asset under the same external conditions.
    # Otherwise a temperature/geometry change could be mistaken for insulation savings.
    if kind == "pipe":
        fixed = (
            "T_medium", "T_ambient", "inner_pipe_diameter", "location",
            "orientation_pipe", "average_air_velocity", "height_pipe", "alpha_inner",
        )
    elif kind == "process":
        fixed = ("T_medium", "T_ambient", "contact_with_soil", "length", "width", "height")
    else:
        raise ValueError("type must be 'pipe' or 'process'.")
    for key in fixed:
        if baseline.get(key) != improved.get(key):
            raise ValueError(f"Baseline and improved values for {key!r} must match.")
    if kind == "pipe":
        length = _positive_number(case["pipe_length_m"], "pipe_length_m")
        before_w = heat_loss_per_length_pipe(**baseline) * length
        after_w = heat_loss_per_length_pipe(**improved) * length
        capex_eur = capex_pipe_insulation(
            **cost,
            outer_insulation_diameters=improved["outer_insulation_diameters"],
            inner_insulation_diameters=improved["inner_insulation_diameters"],
        ) * length
    elif kind == "process":
        before_w = heat_loss_cube(**baseline)
        after_w = heat_loss_cube(**improved)
        capex_eur = capex_process_insulation(
            **cost,
            contact_with_soil=improved["contact_with_soil"],
            length=improved["length"],
            width=improved["width"],
            height=improved["height"],
            insulation_thicknesses=improved["insulation_thicknesses"],
        )
    else:
        raise ValueError("type must be 'pipe' or 'process'.")

    savings_w = before_w - after_w
    result: dict[str, float | str] = {
        "name": str(case.get("name", kind)),
        "type": kind,
        "heat_loss_before_w": float(before_w),
        "heat_loss_after_w": float(after_w),
        "heat_saving_w": float(savings_w),
        "investment_cost_eur": float(capex_eur),
    }
    if "operating" in case:
        operating = case["operating"]
        hours = _nonnegative_number(operating["hours_per_year"], "hours_per_year")
        if hours > 8784:
            raise ValueError("hours_per_year must not exceed 8784.")
        efficiency = _positive_number(operating["heat_source_efficiency"], "heat_source_efficiency")
        if efficiency > 1:
            raise ValueError("heat_source_efficiency must be <= 1.")
        price = _nonnegative_number(operating["energy_price_eur_per_kwh"], "energy_price_eur_per_kwh")
        # Avoided thermal power (W) -> purchased energy (kWh/year).
        energy_saved_kwh = savings_w * hours / (1000 * efficiency)
        result["purchased_energy_saving_kwh_per_year"] = energy_saved_kwh
        result["annual_energy_cost_saving_eur"] = energy_saved_kwh * price
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ETA Measures insulation examples")
    parser.add_argument("parameters", type=Path, help="JSON file containing a cases list")
    args = parser.parse_args()
    with args.parameters.open(encoding="utf-8") as source:
        config = json.load(source)
    if not isinstance(config, dict) or not isinstance(config.get("cases"), list):
        parser.error("JSON must contain a 'cases' list.")
    measure = ThermalInsulation()
    for case in config["cases"]:
        print(json.dumps(measure.evaluate(case), indent=2))


if __name__ == "__main__":
    main()
