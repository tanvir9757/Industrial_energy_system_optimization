"""ETA industrial use case with generic configured measure candidates.

Runtime inputs (all in ``use_case_repository_for_ses/data``):
    config.yaml
    agg_periods.csv
    agg_counts.csv
    scenario_two.csv

The base use case currently models electricity purchasing and electrical demand.
The measure side is generic: joint_system.py iterates configured assets and
measures, asks the bridge to evaluate each measure, and adds the resulting
MeasureCandidate to ETA Components.

Run from the use-case repository root:
    PYTHONPATH=.. poetry run python -m use_case_repository_for_ses.joint_system
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import xarray as xr
import yaml

import eta_components.milp_component_library as mcl

from .insulation_integration import (
    MeasureCandidate,
    add_measure_candidate,
    evaluate_measure_candidate,
)


DATA_DIR = Path(__file__).resolve().parent / "data"
CONFIG_FILE = DATA_DIR / "config.yaml"


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def load_config() -> dict[str, Any]:
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_FILE}"
        )

    with CONFIG_FILE.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)

    if not isinstance(config, dict):
        raise ValueError(
            "config.yaml must contain a YAML mapping at the top level"
        )

    for section in (
        "inputs",
        "optimization",
        "assets",
        "measures",
    ):
        if section not in config:
            raise ValueError(
                f"config.yaml is missing the {section!r} section"
            )

    inputs = config["inputs"]
    if not isinstance(inputs, dict):
        raise ValueError("inputs must be a mapping")

    for key in (
        "periods_csv",
        "counts_csv",
        "scenario_csv",
    ):
        _nonempty_string(
            inputs.get(key),
            f"inputs.{key}",
        )

    optimization = config["optimization"]
    if not isinstance(optimization, dict):
        raise ValueError("optimization must be a mapping")

    n_years = optimization.get("n_years")
    if (
        isinstance(n_years, bool)
        or not isinstance(n_years, int)
        or n_years <= 0
    ):
        raise ValueError(
            "optimization.n_years must be a positive integer"
        )

    discount_rate = optimization.get("discount_rate")
    if (
        isinstance(discount_rate, bool)
        or not isinstance(discount_rate, (int, float))
        or not 0 <= float(discount_rate) < 1
    ):
        raise ValueError(
            "optimization.discount_rate must be in [0, 1)"
        )

    _nonempty_string(
        optimization.get("solver"),
        "optimization.solver",
    )

    mip_rel_gap = optimization.get("mip_rel_gap")
    if (
        isinstance(mip_rel_gap, bool)
        or not isinstance(mip_rel_gap, (int, float))
        or float(mip_rel_gap) < 0
    ):
        raise ValueError(
            "optimization.mip_rel_gap must be nonnegative"
        )

    assets = config["assets"]
    if not isinstance(assets, dict) or not assets:
        raise ValueError(
            "assets must be a nonempty mapping"
        )

    component_ids: set[str] = set()
    for asset_id, raw_asset in assets.items():
        _nonempty_string(asset_id, "asset id")
        if not isinstance(raw_asset, dict):
            raise ValueError(
                f"Asset {asset_id!r} must be a mapping"
            )

        component_id = _nonempty_string(
            raw_asset.get("component_id"),
            f"assets.{asset_id}.component_id",
        )
        if component_id in component_ids:
            raise ValueError(
                f"Duplicate component_id {component_id!r}"
            )
        component_ids.add(component_id)

        _nonempty_string(
            raw_asset.get("carrier"),
            f"assets.{asset_id}.carrier",
        )
        _nonempty_string(
            raw_asset.get("demand_column"),
            f"assets.{asset_id}.demand_column",
        )

        efficiency = raw_asset.get(
            "conversion_efficiency"
        )
        if (
            isinstance(efficiency, bool)
            or not isinstance(
                efficiency, (int, float)
            )
            or not 0 < float(efficiency) <= 1
        ):
            raise ValueError(
                f"assets.{asset_id}.conversion_efficiency "
                "must be in (0, 1]"
            )

    measures = config["measures"]
    if not isinstance(measures, list) or not measures:
        raise ValueError(
            "measures must be a nonempty list"
        )

    measure_ids: set[str] = set()
    targets_seen: set[str] = set()

    for index, measure in enumerate(measures):
        if not isinstance(measure, dict):
            raise ValueError(
                f"measures[{index}] must be a mapping"
            )

        measure_id = _nonempty_string(
            measure.get("id"),
            f"measures[{index}].id",
        )
        if measure_id in measure_ids:
            raise ValueError(
                f"Duplicate measure id {measure_id!r}"
            )
        measure_ids.add(measure_id)

        _nonempty_string(
            measure.get("type"),
            f"measures[{index}].type",
        )

        target_asset = _nonempty_string(
            measure.get("target_asset"),
            f"measures[{index}].target_asset",
        )
        if target_asset not in assets:
            raise ValueError(
                f"Measure {measure_id!r} targets unknown "
                f"asset {target_asset!r}"
            )

        # Safe default until explicit exclusivity/interaction constraints are
        # implemented: do not silently stack two retrofit candidates on the
        # same asset and double-count their benefits.
        if target_asset in targets_seen:
            raise ValueError(
                f"Multiple configured measures target asset "
                f"{target_asset!r}. Measure interaction/exclusivity "
                "must be modelled explicitly before stacking them."
            )
        targets_seen.add(target_asset)

        if not isinstance(measure.get("case"), dict):
            raise ValueError(
                f"measures[{index}].case must be a mapping"
            )

    return config


def annual_to_hourly(
    series,
    *,
    years,
    n_periods,
):
    return {
        (year, period, hour): float(
            series.loc[year]
        )
        for year in years
        for period in range(
            1, n_periods + 1
        )
        for hour in range(1, 25)
    }


def build_demand_profile(
    periods: pd.DataFrame,
    *,
    demand_column: str,
    years,
) -> dict[tuple[int, int, int], float]:
    if demand_column not in periods:
        raise ValueError(
            f"agg_periods.csv is missing demand column "
            f"{demand_column!r}"
        )

    if periods[demand_column].isna().any():
        raise ValueError(
            f"{demand_column} must not contain missing values"
        )

    if (periods[demand_column] < 0).any():
        raise ValueError(
            f"{demand_column} must be nonnegative"
        )

    return {
        (
            year,
            int(period) + 1,
            int(hour) + 1,
        ): float(demand)
        for year in years
        for (period, hour), demand
        in periods[demand_column].items()
    }


def main() -> None:
    config = load_config()

    inputs = config["inputs"]
    optimization = config["optimization"]
    assets_config = config["assets"]
    measures_config = config["measures"]

    n_years = int(
        optimization["n_years"]
    )
    discount_rate = float(
        optimization["discount_rate"]
    )
    solver = optimization["solver"]
    mip_rel_gap = float(
        optimization["mip_rel_gap"]
    )

    periods = pd.read_csv(
        DATA_DIR / inputs["periods_csv"],
        index_col=[0, 1],
    )
    counts = pd.read_csv(
        DATA_DIR / inputs["counts_csv"],
        index_col="cluster",
    )["count"].astype(float)
    scenario = pd.read_csv(
        DATA_DIR / inputs["scenario_csv"],
        header=[0, 1],
        index_col=0,
    )
    scenario.index = scenario.index.astype(int)

    expected_period_index = {
        (period, hour)
        for period in range(len(counts))
        for hour in range(24)
    }
    if set(periods.index.to_list()) != expected_period_index:
        raise ValueError(
            "agg_periods.csv must have periods 0..N-1 "
            "and hours 0..23"
        )

    required_years = set(
        range(1, n_years + 1)
    )
    if not required_years.issubset(
        set(scenario.index)
    ):
        raise ValueError(
            f"scenario_two.csv must contain years "
            f"1..{n_years}"
        )

    required_scenario_columns = [
        ("electricity", "unit_price"),
        ("electricity", "emissions_per_unit"),
        ("co2", "unit_price"),
    ]
    for column in required_scenario_columns:
        if column not in scenario:
            raise ValueError(
                f"{inputs['scenario_csv']} is missing "
                f"{column}"
            )

    years = range(
        1, n_years + 1
    )
    n_periods = len(counts)

    weights = {
        (
            year,
            int(cluster) + 1,
        ): float(count)
        for year in years
        for cluster, count in counts.items()
    }

    system = mcl.systems.BasicSystem(
        n_years=n_years,
        n_periods=n_periods,
        n_time_steps=24,
        step_length=1,
    )

    # The base industrial model currently has one purchased-energy carrier.
    # The measure bridge itself no longer depends on this assumption.
    electricity = mcl.networks.Electrical(
        "el_net",
        {},
        system,
    )
    networks_by_carrier = {
        "electricity": electricity,
    }

    mcl.traders.SimpleSeller(
        "el_seller",
        {
            "unit_price": annual_to_hourly(
                scenario[
                    ("electricity", "unit_price")
                ],
                years=years,
                n_periods=n_periods,
            ),
            "emissions_per_unit": (
                annual_to_hourly(
                    scenario[
                        (
                            "electricity",
                            "emissions_per_unit",
                        )
                    ],
                    years=years,
                    n_periods=n_periods,
                )
            ),
        },
        system,
        network=electricity,
    )

    # ------------------------------------------------------------------
    # Assets
    # ------------------------------------------------------------------
    asset_profiles: dict[
        str,
        dict[tuple[int, int, int], float],
    ] = {}
    normalized_assets: dict[str, dict[str, Any]] = {}

    for asset_id, raw_asset in assets_config.items():
        asset = dict(raw_asset)
        asset["id"] = asset_id
        normalized_assets[asset_id] = asset

        carrier = asset["carrier"]
        if carrier != "electricity":
            raise ValueError(
                f"Asset {asset_id!r} uses carrier "
                f"{carrier!r}, but the current base use case "
                "only builds the electricity supply network."
            )

        demand_w = build_demand_profile(
            periods,
            demand_column=asset["demand_column"],
            years=years,
        )
        asset_profiles[asset_id] = demand_w

        sink_profile = {
            point: -value
            for point, value in demand_w.items()
        }

        mcl.sources_sinks.SimpleElectricitySink(
            asset["component_id"],
            {"P_in": sink_profile},
            system,
            electrical_network=electricity,
        )

    # ------------------------------------------------------------------
    # Measures
    # ------------------------------------------------------------------
    candidates: list[MeasureCandidate] = []

    for measure_config in measures_config:
        asset_id = measure_config[
            "target_asset"
        ]
        asset = normalized_assets[
            asset_id
        ]

        candidate = evaluate_measure_candidate(
            measure_config,
            asset_config=asset,
            demand_w=asset_profiles[asset_id],
        )
        candidates.append(candidate)

        add_measure_candidate(
            candidate,
            system,
            networks_by_carrier=(
                networks_by_carrier
            ),
        )

    # ------------------------------------------------------------------
    # Existing carbon-price contribution
    # ------------------------------------------------------------------
    co2_cost_per_wh = annual_to_hourly(
        scenario[
            (
                "electricity",
                "emissions_per_unit",
            )
        ]
        * scenario[
            ("co2", "unit_price")
        ],
        years=years,
        n_periods=n_periods,
    )

    electricity_purchased = system.get_var(
        "el_seller__amount"
    )
    carbon_da = xr.DataArray(
        [
            [
                [
                    co2_cost_per_wh[
                        (
                            year,
                            period,
                            hour,
                        )
                    ]
                    for hour in range(1, 25)
                ]
                for period in range(
                    1, n_periods + 1
                )
            ]
            for year in years
        ],
        dims=(
            "year",
            "period",
            "time",
        ),
        coords={
            "year": list(years),
            "period": list(
                range(1, n_periods + 1)
            ),
            "time": list(
                range(1, 25)
            ),
        },
    )

    system.add_objective_term(
        "carbon_cost",
        electricity_purchased * carbon_da,
        kind="opex",
    )

    system.set_objective(
        mcl.objectives.NetPresentValue(
            "npc",
            {
                "interest": discount_rate,
                "weights": weights,
                "emission_cost": 0,
                "sense": "minimize",
            },
            system,
        )
    )

    result = system.solve(
        solver=solver,
        options={
            "mip_rel_gap": mip_rel_gap,
        },
    )

    print(
        "\n=== ETA Components: "
        "generic configured measures ==="
    )
    print(result.solve_info)

    for candidate in candidates:
        selected = result.vars[
            f"{candidate.measure_id}__is_bought"
        ]
        metadata = candidate.metadata

        print(
            f"\nMeasure: "
            f"{candidate.measure_id}"
        )
        print(
            "Selected:",
            bool(
                round(
                    float(
                        selected.values.item()
                    )
                )
            ),
        )
        print(
            "Type:",
            candidate.measure_type,
        )
        print(
            "Target asset:",
            metadata.get("target_asset"),
        )
        print(
            "ETA Measures case:",
            metadata.get(
                "eta_measures_case"
            ),
        )
        print(
            "Thermal saving: W",
            metadata.get(
                "thermal_saving_w"
            ),
        )
        print(
            "Potential input-demand reduction "
            "before clipping: W",
            metadata.get(
                "potential_input_reduction_w"
            ),
        )
        print(
            "Investment cost: EUR",
            candidate.investment_cost_eur,
        )

    print(
        "\nObjective: EUR",
        getattr(
            result.solve_info,
            "objective_value",
            "see solver output",
        ),
    )


if __name__ == "__main__":
    main()
