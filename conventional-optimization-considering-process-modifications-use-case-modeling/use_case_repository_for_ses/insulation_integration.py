"""Generic ETA Measures -> ETA Components measure bridge.

Core abstraction:
    ETA Measure physics -> MeasureCandidate -> one or more DemandImpact profiles
    -> one binary selectable ETA Components unit.

The generic core is deliberately independent of a specific asset name.  The
current implemented measure evaluator is thermal insulation.  Compatibility
wrappers for the earlier electricity-insulation API are kept so the existing
demo/tests continue to work.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

import xarray as xr

from eta_measures.model import ThermalInsulation
import eta_components.milp_component_library as mcl
from eta_components.milp_component_library.units.base_unit import BaseStandaloneUnit

TimeKey = tuple[int, int, int]


def _positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _nonnegative_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite nonnegative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return result


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _validate_demand_profile(
    demand_w: Mapping[TimeKey, float],
) -> dict[TimeKey, float]:
    if not demand_w:
        raise ValueError("demand_w must not be empty")

    validated: dict[TimeKey, float] = {}
    for key, value in demand_w.items():
        if (
            not isinstance(key, tuple)
            or len(key) != 3
            or any(
                isinstance(i, bool) or not isinstance(i, int) or i < 1
                for i in key
            )
        ):
            raise ValueError(f"Invalid (year, period, time) key: {key!r}")

        validated[key] = _nonnegative_finite(
            value, f"demand_w[{key!r}]"
        )

    return validated


@dataclass(frozen=True)
class DemandImpact:
    """One time-dependent reduction applied to one system demand target."""

    target_id: str
    carrier: str
    reduction_profile_w: Mapping[TimeKey, float]


@dataclass(frozen=True)
class MeasureCandidate:
    """Optimization-ready result of evaluating one physical measure instance."""

    measure_id: str
    measure_type: str
    investment_cost_eur: float
    impacts: tuple[DemandImpact, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)


def make_reduction_profile(
    potential_reduction_w: float,
    *,
    demand_w: Mapping[TimeKey, float],
) -> dict[TimeKey, float]:
    """Clip a constant potential reduction to the actual target load.

    This retains the current conservative approximation:
    reduction[t] = min(potential_reduction, demand[t]).

    The abstraction is the resulting profile, not the constant saving.  A future
    measure evaluator can therefore provide a different time-dependent profile
    without changing the ETA Components adapter.
    """
    potential = _nonnegative_finite(
        potential_reduction_w, "potential_reduction_w"
    )
    demand = _validate_demand_profile(demand_w)
    return {
        key: min(potential, value)
        for key, value in demand.items()
    }


def calculate_insulation_candidate(
    measure_config: Mapping[str, Any],
    *,
    asset_config: Mapping[str, Any],
    demand_w: Mapping[TimeKey, float],
) -> MeasureCandidate:
    """Evaluate one thermal-insulation measure and map it to its target asset."""
    measure_id = _nonempty_string(
        measure_config.get("id"), "measure.id"
    )
    target_asset = _nonempty_string(
        measure_config.get("target_asset"), "measure.target_asset"
    )

    asset_id = _nonempty_string(
        asset_config.get("id"), "asset.id"
    )
    if target_asset != asset_id:
        raise ValueError(
            f"Measure {measure_id!r} targets {target_asset!r}, "
            f"but asset {asset_id!r} was supplied"
        )

    target_id = _nonempty_string(
        asset_config.get("component_id"), "asset.component_id"
    )
    carrier = _nonempty_string(
        asset_config.get("carrier"), "asset.carrier"
    )

    efficiency = _positive_finite(
        asset_config.get("conversion_efficiency"),
        "asset.conversion_efficiency",
    )
    if efficiency > 1.0:
        raise ValueError("asset.conversion_efficiency must be <= 1")

    case = measure_config.get("case")
    if not isinstance(case, dict):
        raise ValueError(f"Measure {measure_id!r} must contain a case mapping")

    result = ThermalInsulation().evaluate(case)

    heat_saving_w = _positive_finite(
        result["heat_saving_w"], "heat_saving_w"
    )
    investment_cost_eur = _nonnegative_finite(
        result["investment_cost_eur"], "investment_cost_eur"
    )

    # ETA Measures returns useful thermal saving.  For the current furnace,
    # purchased electricity avoided = useful heat saving / conversion efficiency.
    potential_input_reduction_w = heat_saving_w / efficiency
    reduction_profile = make_reduction_profile(
        potential_input_reduction_w,
        demand_w=demand_w,
    )

    impact = DemandImpact(
        target_id=target_id,
        carrier=carrier,
        reduction_profile_w=reduction_profile,
    )

    return MeasureCandidate(
        measure_id=measure_id,
        measure_type="thermal_insulation",
        investment_cost_eur=investment_cost_eur,
        impacts=(impact,),
        metadata={
            "eta_measures_case": str(result["name"]),
            "thermal_saving_w": heat_saving_w,
            "potential_input_reduction_w": potential_input_reduction_w,
            "conversion_efficiency": efficiency,
            "target_asset": asset_id,
        },
    )


def evaluate_measure_candidate(
    measure_config: Mapping[str, Any],
    *,
    asset_config: Mapping[str, Any],
    demand_w: Mapping[TimeKey, float],
) -> MeasureCandidate:
    """Dispatch one configured measure to its physical evaluator."""
    measure_type = _nonempty_string(
        measure_config.get("type"), "measure.type"
    )

    if measure_type == "thermal_insulation":
        return calculate_insulation_candidate(
            measure_config,
            asset_config=asset_config,
            demand_w=demand_w,
        )

    raise ValueError(
        f"Unsupported measure type {measure_type!r}. "
        "Add its evaluator in insulation_integration.evaluate_measure_candidate()."
    )


def _profile_data_array(
    system: Any,
    profile: Mapping[TimeKey, float],
) -> xr.DataArray:
    index = system.index
    expected_dims = ("year", "period", "time")

    if (
        any(dim not in index.coords for dim in expected_dims)
        or "scenario" in index.coords
    ):
        raise ValueError(
            "Expected a system with year/period/time dimensions "
            "and no scenario axis"
        )

    years = [int(v) for v in index.coords["year"].values]
    periods = [int(v) for v in index.coords["period"].values]
    times = [int(v) for v in index.coords["time"].values]

    expected = {
        (year, period, time)
        for year in years
        for period in periods
        for time in times
    }

    if set(profile) != expected:
        missing = expected - set(profile)
        extra = set(profile) - expected
        raise ValueError(
            "Profile/system time index mismatch: "
            f"missing={len(missing)}, extra={len(extra)}"
        )

    return xr.DataArray(
        [
            [
                [profile[(year, period, time)] for time in times]
                for period in periods
            ]
            for year in years
        ],
        dims=expected_dims,
        coords={
            "year": years,
            "period": periods,
            "time": times,
        },
    )


class SelectableMeasure(BaseStandaloneUnit):
    """One binary investment that may affect one or more demand networks."""

    _has_investment_decision = True

    def __init__(
        self,
        candidate: MeasureCandidate,
        system: Any,
        *,
        networks_by_carrier: Mapping[str, Any],
    ):
        self.candidate = candidate
        self._registered_networks: list[Any] = []
        self._network_profiles: list[tuple[Any, xr.DataArray]] = []

        if not candidate.impacts:
            raise ValueError(
                f"Measure {candidate.measure_id!r} has no demand impacts"
            )

        for impact in candidate.impacts:
            if impact.carrier not in networks_by_carrier:
                raise ValueError(
                    f"No ETA Components network registered for carrier "
                    f"{impact.carrier!r}"
                )

            network = networks_by_carrier[impact.carrier]
            profile = _profile_data_array(
                system, impact.reduction_profile_w
            )
            self._network_profiles.append((network, profile))

        super().__init__(
            candidate.measure_id,
            {
                "investment_eur": candidate.investment_cost_eur,
            },
            system,
        )

    def build(self) -> None:
        decision = self.system.add_variable(
            f"{self.name}__is_bought",
            dims=(),
            coords={},
            binary=True,
        )
        self.vars["is_bought"] = decision

        for network, profile in self._network_profiles:
            network.register_unit(
                self,
                decision * profile,
                mcl.networks.PowerSign.POSITIVE,
            )
            self._registered_networks.append(network)

        self.system.add_objective_term(
            f"{self.name}__investment",
            float(self.data["investment_eur"]) * decision,
            kind="capex",
        )

    def unregister(self) -> None:
        for network in self._registered_networks:
            network.unregister_unit(self)
        self.system.unregister_unit(self)

    @property
    def time_step_cost(self) -> float:
        return 0.0

    @property
    def annual_cost(self) -> float:
        return 0.0

    @property
    def onetime_cost(self) -> float:
        return 0.0

    @property
    def emissions(self) -> float:
        return 0.0


def add_measure_candidate(
    candidate: MeasureCandidate,
    system: Any,
    *,
    networks_by_carrier: Mapping[str, Any],
) -> SelectableMeasure:
    """Register one generic optimization-ready measure candidate."""
    return SelectableMeasure(
        candidate,
        system,
        networks_by_carrier=networks_by_carrier,
    )


# ---------------------------------------------------------------------------
# Backward-compatible electricity-insulation API
# ---------------------------------------------------------------------------
# Keep this section so the existing demo and the 7 integration tests continue
# to work while joint_system.py moves to the generic candidate abstraction.


@dataclass(frozen=True)
class ElectricityInsulationEffect:
    measure_name: str
    target_id: str
    heat_saving_w: float
    avoided_electricity_w: float
    investment_cost_eur: float
    conversion_efficiency: float


def calculate_electricity_effect(
    case: dict[str, Any],
    *,
    target_id: str,
    conversion_efficiency: float,
) -> ElectricityInsulationEffect:
    if not isinstance(target_id, str) or not target_id.strip():
        raise ValueError(
            "target_id must be a nonempty model component identifier"
        )

    efficiency = _positive_finite(
        conversion_efficiency, "conversion_efficiency"
    )
    if efficiency > 1.0:
        raise ValueError("conversion_efficiency must be <= 1")

    result = ThermalInsulation().evaluate(case)
    saving = _positive_finite(
        result["heat_saving_w"], "heat_saving_w"
    )
    cost = _nonnegative_finite(
        result["investment_cost_eur"], "investment_cost_eur"
    )

    return ElectricityInsulationEffect(
        measure_name=str(result["name"]),
        target_id=target_id,
        heat_saving_w=saving,
        avoided_electricity_w=saving / efficiency,
        investment_cost_eur=cost,
        conversion_efficiency=efficiency,
    )


def make_savings_profile(
    effect: ElectricityInsulationEffect,
    *,
    target_id: str,
    demand_w: Mapping[TimeKey, float],
) -> dict[TimeKey, float]:
    if target_id != effect.target_id:
        raise ValueError(
            "Effect target_id does not match supplied demand target"
        )

    return make_reduction_profile(
        effect.avoided_electricity_w,
        demand_w=demand_w,
    )


class SelectableElectricityInsulation(SelectableMeasure):
    def __init__(
        self,
        name: str,
        effect: ElectricityInsulationEffect,
        system: Any,
        *,
        electrical_network: Any,
        savings_profile_w: Mapping[TimeKey, float],
    ):
        candidate = MeasureCandidate(
            measure_id=name,
            measure_type="thermal_insulation",
            investment_cost_eur=effect.investment_cost_eur,
            impacts=(
                DemandImpact(
                    target_id=effect.target_id,
                    carrier="electricity",
                    reduction_profile_w=savings_profile_w,
                ),
            ),
            metadata={
                "eta_measures_case": effect.measure_name,
                "thermal_saving_w": effect.heat_saving_w,
                "potential_input_reduction_w": (
                    effect.avoided_electricity_w
                ),
                "conversion_efficiency": (
                    effect.conversion_efficiency
                ),
            },
        )

        super().__init__(
            candidate,
            system,
            networks_by_carrier={
                "electricity": electrical_network,
            },
        )


def add_electricity_insulation(
    name: str,
    effect: ElectricityInsulationEffect,
    system: Any,
    *,
    electrical_network: Any,
    target_id: str,
    demand_w: Mapping[TimeKey, float],
) -> SelectableElectricityInsulation:
    profile = make_savings_profile(
        effect,
        target_id=target_id,
        demand_w=demand_w,
    )
    return SelectableElectricityInsulation(
        name,
        effect,
        system,
        electrical_network=electrical_network,
        savings_profile_w=profile,
    )
