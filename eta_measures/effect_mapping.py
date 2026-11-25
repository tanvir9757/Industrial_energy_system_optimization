"""Mapping helpers from measures to effects.

The domain classes in :mod:`eta_measures.model` define measures and their meta
information. This module contains example mapping helpers that turn a measure
instance plus context into one or more solver-agnostic effects from
:mod:`eta_measures.effects`.

In addition to single-measure mappings, the module provides a small prototype
for interaction-aware combination mapping. That prototype can validate
``requires`` and ``excludes`` relationships and can merge selected overlapping
``DemandReduction`` effects. It also emits structured composition metadata for
selected synergies so downstream model builders can wire the coupled effects
explicitly.
"""

from __future__ import annotations

from enum import StrEnum
from dataclasses import dataclass, field, replace
from typing import Any
from eta_measures.effects import (
    CommoditySubstitution,
    CapacityChange,
    DemandReduction,
    Effect,
    EfficiencyChange,
    HeatRecoveryDemandCoupling,
    LossReduction,
    RecoveryPotential,
)
from eta_measures.graph_ids import CommodityId, TargetId, parse_commodity, parse_target_id
from eta_measures.interactions import (
    InteractionContext,
    InteractionKind,
    InteractionScope,
    MEASURE_INTERACTION_CATALOG,
    MeasureInteraction,
    find_interaction,
)
from eta_measures.model import (
    AlternativeHeatAndCoolingSupply,
    CentralizedSupply,
    EductPreheating,
    EfficientConsumptionTechnology,
    EfficientSupplyTechnology,
    LeakageReduction,
    PassiveCoolingInsteadOfActive,
    PressureOrTemperatureLevelReduction,
    ThermalInsulation,
    TransformationMeasure,
    TechnologySwitch,
    WasteHeatRecovery,
    EfficientLubricants,
    VariableSpeedDriveControl,
)

_INTERACTION_CONTEXT_KWARG_NAMES = frozenset({"location_tag"})

# ---------------------------------------------------------------------------
# Abstract mapping contract
#
# These definitions describe what a measure type needs in order to be mapped:
# which graph-target roles must be bound, which parameters are required, and
# which effect types are expected as mapping results.
#
# They do not yet represent a concrete application in a specific energy system.
# ---------------------------------------------------------------------------


class TargetRole(StrEnum):
    """Semantic role of a graph target within a measure mapping.

    This is intentionally different from ``TargetId.kind``:
    - ``TargetId.kind`` describes what kind of graph object something is
      (sink, unit, arc, net)
    - ``TargetRole`` describes how that graph object is used by a specific
      measure mapping
    """

    TARGET_SINK = "target_sink"
    TARGET_ARC = "target_arc"
    TARGET_UNIT = "target_unit"
    SOURCE_ID = "source_id"
    SINK_ID = "sink_id"


@dataclass(frozen=True, slots=True, kw_only=True)
class ParameterSpec:
    """Describe one input parameter needed for mapping a measure to effects.

    We keep the first version intentionally small:
    - ``name`` identifies the parameter in mapping input data
    - ``required`` indicates whether the parameter must be present
    - ``description`` gives a short domain explanation
    """

    name: str
    required: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("ParameterSpec name must not be blank.")


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasureMappingRule:
    """Abstract mapping contract for one transformation-measure type.

    A mapping rule describes what a valid concrete measure assignment must
    provide before effects can be instantiated.
    """

    measure_type: type[TransformationMeasure]
    required_target_roles: tuple[TargetRole, ...]
    optional_target_roles: tuple[TargetRole, ...] = ()
    parameters: tuple[ParameterSpec, ...] = ()
    produced_effect_types: tuple[type[Effect], ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if not issubclass(self.measure_type, TransformationMeasure):
            raise TypeError("measure_type must be a TransformationMeasure subclass.")

    def required_parameter_names(self) -> tuple[str, ...]:
        """Return the names of required mapping parameters."""

        return tuple(parameter.name for parameter in self.parameters if parameter.required)

    def optional_parameter_names(self) -> tuple[str, ...]:
        """Return the names of optional mapping parameters."""

        return tuple(parameter.name for parameter in self.parameters if not parameter.required)

    def supports_role(self, role: TargetRole) -> bool:
        """Return whether the rule supports the given target role."""

        return role in self.required_target_roles or role in self.optional_target_roles


@dataclass(frozen=True, slots=True, kw_only=True)
class InteractionCompositionRule:
    """Describe how a cataloged interaction is implemented during composition.

    The rule connects descriptive catalog entries from :mod:`eta_measures.interactions`
    to concrete effect-composition behavior. It is intentionally solver-agnostic:
    the rule says which effect types must be present and which metadata effect is
    emitted, while the downstream model builder still owns the equations.
    """

    interaction_kind: InteractionKind
    measure_types: tuple[type[TransformationMeasure], type[TransformationMeasure]]
    required_effect_types: tuple[type[Effect], ...]
    produced_effect_types: tuple[type[Effect], ...]
    strategy: str
    notes: str = ""

    def __post_init__(self) -> None:
        if len(self.measure_types) != 2:
            raise ValueError("InteractionCompositionRule must reference exactly two measure types.")
        for measure_type in self.measure_types:
            if not issubclass(measure_type, TransformationMeasure):
                raise TypeError("measure_types must contain TransformationMeasure subclasses.")
        if not self.required_effect_types:
            raise ValueError("required_effect_types must not be empty.")
        for effect_type in self.required_effect_types + self.produced_effect_types:
            if not issubclass(effect_type, Effect):
                raise TypeError("effect types must be Effect subclasses.")
        if not self.produced_effect_types:
            raise ValueError("produced_effect_types must not be empty.")
        if not self.strategy.strip():
            raise ValueError("strategy must not be blank.")

    def matches_interaction(self, interaction: MeasureInteraction) -> bool:
        """Return whether this rule implements the given catalog interaction."""

        return self.interaction_kind == interaction.kind and frozenset(self.measure_types) == frozenset(
            interaction.measure_types
        )


# ---------------------------------------------------------------------------
# Mapping-specific exceptions
# ---------------------------------------------------------------------------


class MeasureInteractionError(ValueError):
    """Raised when a selected measure combination violates an interaction rule.

    The exception is used by :func:`effects_for_measure_combination` whenever a
    chosen set of measures is inconsistent with the curated interaction catalog.
    """


class MeasureAssignmentError(ValueError):
    """Raised when a concrete measure-to-graph assignment is inconsistent."""


# ---------------------------------------------------------------------------
# Mapping-rule registry
#
# This registry makes the abstract mapping contract explicit for selected
# measure types. The actual dispatch in effects_for_measure(...) still performs
# the concrete mapping for now.
# ---------------------------------------------------------------------------

THERMAL_INSULATION_MAPPING_RULE = MeasureMappingRule(
    measure_type=ThermalInsulation,
    required_target_roles=(TargetRole.TARGET_SINK,),
    parameters=(
        ParameterSpec(
            name="commodity",
            description="Commodity of the affected sink demand.",
        ),
        ParameterSpec(
            name="reduction_fraction",
            description="Relative demand reduction caused by the insulation measure.",
        ),
    ),
    produced_effect_types=(DemandReduction,),
    notes="Thermal insulation is currently mapped as a demand reduction at a sink target.",
)

LEAKAGE_REDUCTION_MAPPING_RULE = MeasureMappingRule(
    measure_type=LeakageReduction,
    required_target_roles=(TargetRole.TARGET_ARC,),
    parameters=(
        ParameterSpec(
            name="commodity",
            description="Commodity flowing through the affected transfer arc.",
        ),
        ParameterSpec(
            name="reduction_fraction",
            description="Relative reduction of baseline losses on the arc.",
        ),
    ),
    produced_effect_types=(LossReduction,),
    notes="Leakage reduction is currently modeled as loss reduction on an existing arc.",
)

TECHNOLOGY_SWITCH_MAPPING_RULE = MeasureMappingRule(
    measure_type=TechnologySwitch,
    required_target_roles=(TargetRole.TARGET_UNIT,),
    parameters=(
        ParameterSpec(
            name="commodity",
            description="Commodity of the affected unit.",
        ),
        ParameterSpec(
            name="delta_fraction",
            description="Relative efficiency change caused by the technology switch.",
        ),
    ),
    produced_effect_types=(EfficiencyChange,),
    notes=(
        "Technology switch is currently mapped as an efficiency change on a unit. "
        "Capacity and commodity substitution effects remain separate future mappings."
    ),
)

EFFICIENT_CONSUMPTION_TECHNOLOGY_MAPPING_RULE = MeasureMappingRule(
    measure_type=EfficientConsumptionTechnology,
    required_target_roles=(TargetRole.TARGET_UNIT,),
    parameters=(
        ParameterSpec(
            name="commodity",
            description="Commodity of the affected consumption unit.",
        ),
        ParameterSpec(
            name="delta_fraction",
            description="Relative efficiency improvement of the affected unit.",
        ),
    ),
    produced_effect_types=(EfficiencyChange,),
    notes="Efficient consumption technology is currently mapped as efficiency change on a unit.",
)

PRESSURE_OR_TEMPERATURE_LEVEL_REDUCTION_MAPPING_RULE = MeasureMappingRule(
    measure_type=PressureOrTemperatureLevelReduction,
    required_target_roles=(TargetRole.TARGET_SINK,),
    parameters=(
        ParameterSpec(
            name="commodity",
            description="Commodity of the affected sink demand.",
        ),
        ParameterSpec(
            name="reduction_fraction",
            description="Relative demand reduction caused by lowering the pressure or temperature level.",
        ),
    ),
    produced_effect_types=(DemandReduction,),
    notes="Pressure or temperature level reduction is currently mapped as demand reduction at a sink target.",
)

WASTE_HEAT_RECOVERY_MAPPING_RULE = MeasureMappingRule(
    measure_type=WasteHeatRecovery,
    required_target_roles=(TargetRole.SOURCE_ID, TargetRole.SINK_ID),
    parameters=(
        ParameterSpec(
            name="source_commodity",
            description="Commodity available at the recovery source.",
        ),
        ParameterSpec(
            name="sink_commodity",
            description="Commodity delivered to the receiving sink.",
        ),
        ParameterSpec(
            name="recoverable_load",
            description="Maximum recoverable load that can be coupled.",
        ),
        ParameterSpec(
            name="coupling_efficiency",
            description="Effective coupling efficiency of the recovery path.",
        ),
    ),
    produced_effect_types=(RecoveryPotential,),
    notes="Waste-heat recovery is modeled as a source-to-sink recovery potential.",
)

CENTRALIZED_SUPPLY_MAPPING_RULE = MeasureMappingRule(
    measure_type=CentralizedSupply,
    required_target_roles=(TargetRole.TARGET_ARC,),
    parameters=(
        ParameterSpec(
            name="commodity",
            description="Commodity on the affected arc.",
        ),
        ParameterSpec(
            name="delta_fraction",
            description="Relative change in capacity on the affected arc.",
        ),
    ),
    produced_effect_types=(CapacityChange,),
    notes="Centralized supply is modeled as a capacity change on an existing arc.",
)

EFFICIENT_SUPPLY_TECHNOLOGY_MAPPING_RULE = MeasureMappingRule(
    measure_type=EfficientSupplyTechnology,
    required_target_roles=(TargetRole.TARGET_UNIT,),
    parameters=(
        ParameterSpec(
            name="commodity",
            description="Commodity of the affected supply unit.",
        ),
        ParameterSpec(
            name="delta_fraction",
            description="Relative change in usable generation/transfer capacity.",
        ),
    ),
    produced_effect_types=(CapacityChange,),
    notes=(
        "Efficient supply technology is modeled as capacity change on a unit (v1)."
        "Optional efficiency gains may be modeled separately via EfficiencyChange later."
    ),
)

EFFICIENT_LUBRICANTS_MAPPING_RULE = MeasureMappingRule(
    measure_type=EfficientLubricants,
    required_target_roles=(TargetRole.TARGET_UNIT,),
    parameters=(
        ParameterSpec(
            name="commodity",
            description="Commodity of the affected lubricated unit.",
        ),
        ParameterSpec(
            name="delta_fraction",
            description="Relative efficiency improvement caused by reduced friction losses.",
        ),
    ),
    produced_effect_types=(EfficiencyChange,),
    notes="Efficient lubricants are currently mapped as efficiency change on a unit.",
)

VARIABLE_SPEED_DRIVE_CONTROL_MAPPING_RULE = MeasureMappingRule(
    measure_type=VariableSpeedDriveControl,
    required_target_roles=(TargetRole.TARGET_UNIT,),
    parameters=(
        ParameterSpec(
            name="commodity",
            description="Commodity of the controlled unit.",
        ),
        ParameterSpec(
            name="delta_fraction",
            description="Relative efficiency improvement from variable-speed operation.",
        ),
    ),
    produced_effect_types=(EfficiencyChange,),
    notes="Variable speed drive control is currently mapped as efficiency change on a unit.",
)

EDUCT_PREHEATING_MAPPING_RULE = MeasureMappingRule(
    measure_type=EductPreheating,
    required_target_roles=(TargetRole.TARGET_SINK,),
    parameters=(
        ParameterSpec(
            name="commodity",
            description="Commodity of the affected process heat demand.",
        ),
        ParameterSpec(
            name="reduction_fraction",
            description="Relative external demand reduction caused by educt preheating.",
        ),
    ),
    produced_effect_types=(DemandReduction,),
    notes="Educt preheating is currently mapped as demand reduction at a process sink.",
)

ALTERNATIVE_HEAT_AND_COOLING_SUPPLY_MAPPING_RULE = MeasureMappingRule(
    measure_type=AlternativeHeatAndCoolingSupply,
    required_target_roles=(TargetRole.TARGET_UNIT,),
    parameters=(
        ParameterSpec(
            name="from_commodity",
            description="Baseline commodity or supply concept that is substituted.",
        ),
        ParameterSpec(
            name="to_commodity",
            description="Alternative commodity or supply concept replacing the baseline.",
        ),
        ParameterSpec(
            name="substitution_fraction",
            description="Share of the baseline commodity that is substituted.",
        ),
    ),
    produced_effect_types=(CommoditySubstitution,),
    notes="Alternative heat and cooling supply is currently mapped as commodity substitution on a unit.",
)

PASSIVE_COOLING_INSTEAD_OF_ACTIVE_MAPPING_RULE = MeasureMappingRule(
    measure_type=PassiveCoolingInsteadOfActive,
    required_target_roles=(TargetRole.TARGET_UNIT,),
    parameters=(
        ParameterSpec(
            name="from_commodity",
            description="Baseline active-cooling commodity or supply concept that is substituted.",
        ),
        ParameterSpec(
            name="to_commodity",
            description="Passive or free-cooling commodity or supply concept replacing the baseline.",
        ),
        ParameterSpec(
            name="substitution_fraction",
            description="Share of active cooling that can be substituted by passive cooling.",
        ),
    ),
    produced_effect_types=(CommoditySubstitution,),
    notes="Passive cooling instead of active cooling is currently mapped as commodity substitution on a unit.",
)

MEASURE_MAPPING_RULES: dict[type[TransformationMeasure], MeasureMappingRule] = {
    ThermalInsulation: THERMAL_INSULATION_MAPPING_RULE,
    LeakageReduction: LEAKAGE_REDUCTION_MAPPING_RULE,
    TechnologySwitch: TECHNOLOGY_SWITCH_MAPPING_RULE,
    EfficientConsumptionTechnology: EFFICIENT_CONSUMPTION_TECHNOLOGY_MAPPING_RULE,
    PressureOrTemperatureLevelReduction: PRESSURE_OR_TEMPERATURE_LEVEL_REDUCTION_MAPPING_RULE,
    WasteHeatRecovery: WASTE_HEAT_RECOVERY_MAPPING_RULE,
    CentralizedSupply: CENTRALIZED_SUPPLY_MAPPING_RULE,
    EfficientSupplyTechnology: EFFICIENT_SUPPLY_TECHNOLOGY_MAPPING_RULE,
    EfficientLubricants: EFFICIENT_LUBRICANTS_MAPPING_RULE,
    VariableSpeedDriveControl: VARIABLE_SPEED_DRIVE_CONTROL_MAPPING_RULE,
    EductPreheating: EDUCT_PREHEATING_MAPPING_RULE,
    AlternativeHeatAndCoolingSupply: ALTERNATIVE_HEAT_AND_COOLING_SUPPLY_MAPPING_RULE,
    PassiveCoolingInsteadOfActive: PASSIVE_COOLING_INSTEAD_OF_ACTIVE_MAPPING_RULE,
}

WASTE_HEAT_RECOVERY_EDUCT_PREHEATING_COMPOSITION_RULE = InteractionCompositionRule(
    interaction_kind=InteractionKind.SYNERGY,
    measure_types=(WasteHeatRecovery, EductPreheating),
    required_effect_types=(RecoveryPotential, DemandReduction),
    produced_effect_types=(HeatRecoveryDemandCoupling,),
    strategy="recovered_heat_offsets_preheat_demand",
    notes=(
        "Recovered heat can be coupled to the educt-preheating demand sink when "
        "the recovery sink and demand-reduction target match."
    ),
)

INTERACTION_COMPOSITION_RULES: tuple[InteractionCompositionRule, ...] = (
    WASTE_HEAT_RECOVERY_EDUCT_PREHEATING_COMPOSITION_RULE,
)


def composition_rule_for_interaction(
    interaction: MeasureInteraction,
    rules: tuple[InteractionCompositionRule, ...] = INTERACTION_COMPOSITION_RULES,
) -> InteractionCompositionRule | None:
    """Return the registered composition rule for a catalog interaction."""

    for rule in rules:
        if rule.matches_interaction(interaction):
            return rule
    return None


def mapping_rule_for_measure(measure: TransformationMeasure) -> MeasureMappingRule:
    """Return the abstract mapping rule for the given measure instance.

    This provides the formal mapping contract for a measure type without
    performing the concrete mapping itself.
    """

    measure_type = type(measure)
    try:
        return MEASURE_MAPPING_RULES[measure_type]
    except KeyError as err:
        raise NotImplementedError(f"No mapping rule registered for {measure_type.__name__}.") from err


# ---------------------------------------------------------------------------
# Concrete mapping input
#
# These classes describe a concrete measure application in a real graph
# context: which graph references are used and which numeric parameter values
# should be passed into the effect-mapping layer.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class GraphTargetAssignment:
    """Bind one mapping role of a measure to a graph attachment point.

    Parameters
    ----------
    role:
        Mapping role consumed by the effect-mapping layer, for example
        ``"target_sink"``, ``"target_arc"``, ``"target_unit"``,
        ``"source_id"``, or ``"sink_id"``.
    target_id:
        Concrete graph attachment point.
    commodity:
        Optional commodity carried by the target. For source/sink pair mappings
        this is exported as ``source_commodity`` or ``sink_commodity``. For
        single-target mappings it is exported as the shared ``commodity``.
    """

    role: TargetRole
    target_id: TargetId
    commodity: CommodityId | None = None

    def __post_init__(self) -> None:
        if isinstance(self.role, str):
            object.__setattr__(self, "role", TargetRole(self.role))
        elif not isinstance(self.role, TargetRole):
            raise TypeError("role must be a TargetRole or a matching string value.")
        if isinstance(self.target_id, str):
            object.__setattr__(self, "target_id", parse_target_id(self.target_id))
        elif not isinstance(self.target_id, TargetId):
            raise TypeError("target_id must be a target-id string or a TargetId instance.")
        if isinstance(self.commodity, str):
            object.__setattr__(self, "commodity", parse_commodity(self.commodity))


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasureAssignment:
    """Formalized mapping input for one concrete measure application.

    This is the explicit bridge between a measure instance and the graph-local
    data needed to derive solver-agnostic effects.
    """

    measure: TransformationMeasure
    targets: tuple[GraphTargetAssignment, ...] = ()
    parameter_values: dict[str, Any] = field(default_factory=dict)
    interaction_context: InteractionContext | None = None
    parameter_source: str = ""
    assignment_notes: str = ""

    def to_mapping_kwargs(self) -> dict[str, Any]:
        """Return the legacy keyword arguments expected by ``effects_for_measure``.

        This adapter keeps the current public mapping API usable while the
        repository transitions from loose ``**kwargs`` input toward explicit
        measure-to-graph assignments.
        """

        mapping_kwargs = _mapping_kwargs_without_interaction_context(self.parameter_values)
        seen_roles: set[TargetRole] = set()
        shared_commodity: CommodityId | None = None

        for target in self.targets:
            if target.role in seen_roles:
                raise MeasureAssignmentError(f"Duplicate target role {target.role!r} in measure assignment.")
            seen_roles.add(target.role)
            mapping_kwargs[target.role.value] = target.target_id

            if target.role in {TargetRole.SOURCE_ID, TargetRole.SINK_ID}:
                commodity_key = "source_commodity" if target.role is TargetRole.SOURCE_ID else "sink_commodity"
                if target.commodity is not None:
                    mapping_kwargs.setdefault(commodity_key, target.commodity)
                continue

            if target.commodity is None:
                continue
            if "commodity" in mapping_kwargs:
                continue
            if shared_commodity is None:
                shared_commodity = target.commodity
                continue
            if shared_commodity != target.commodity:
                raise MeasureAssignmentError(
                    "Multiple target commodities found for a single-target mapping. "
                    "Set 'commodity' explicitly in parameter_values."
                )

        if "commodity" not in mapping_kwargs and shared_commodity is not None:
            mapping_kwargs["commodity"] = shared_commodity

        return mapping_kwargs


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasureApplication:
    """Concrete application of a measure together with mapping metadata.

    Parameters
    ----------
    measure:
        Instantiated transformation measure to be mapped.
    mapping_kwargs:
        Keyword arguments passed to :func:`effects_for_measure`.
    interaction_context:
        Optional context that narrows where interactions should be considered
        active. When omitted, the combination logic behaves conservatively and
        assumes that cataloged interactions may apply globally.
    """

    measure: TransformationMeasure
    mapping_kwargs: dict[str, Any]
    interaction_context: InteractionContext | None = None

    def to_assignment(self) -> MeasureAssignment:
        """Return the richer assignment representation for this application."""

        return MeasureAssignment(
            measure=self.measure,
            parameter_values=_mapping_kwargs_without_interaction_context(self.mapping_kwargs),
            interaction_context=self.interaction_context,
        )


# ---------------------------------------------------------------------------
# Single-measure mapping functions
#
# Each helper translates one supported measure type plus concrete assignment
# data into one or more solver-agnostic effects.
# ---------------------------------------------------------------------------


def effects_for_thermal_insulation_as_demand_reduction(
    measure: ThermalInsulation,
    *,
    target_sink: str | TargetId,
    commodity: CommodityId,
    reduction_fraction: float,
) -> tuple[Effect, ...]:
    """Map thermal insulation to a demand-reduction effect.

    The helper interprets insulation as a reduction of thermal demand at a
    target sink. It is intentionally simple and serves as an example for how
    concrete measure classes can be translated into solver-agnostic effects.
    """

    return (
        DemandReduction(
            name=measure.name,
            notes=measure.notes,
            target_id=target_sink,
            commodity=commodity,
            reduction_fraction=reduction_fraction,
        ),
    )


def effects_for_pressure_or_temperature_level_reduction_as_demand_reduction(
    measure: PressureOrTemperatureLevelReduction,
    *,
    target_sink: str | TargetId,
    commodity: CommodityId,
    reduction_fraction: float,
) -> tuple[Effect, ...]:
    """Map setpoint reduction to a demand-reduction effect.

    This example treats lower pressure or temperature levels as a direct demand
    reduction at the affected sink.
    """

    return (
        DemandReduction(
            name=measure.name,
            notes=measure.notes,
            target_id=target_sink,
            commodity=commodity,
            reduction_fraction=reduction_fraction,
        ),
    )


def effects_for_leakage_reduction_as_loss_reduction(
    measure: LeakageReduction,
    *,
    target_arc: str | TargetId,
    commodity: CommodityId,
    reduction_fraction: float,
) -> tuple[Effect, ...]:
    """Interpret LeakageReduction as loss reduction on a graph arc."""
    return (
        LossReduction(
            name=measure.name,
            notes=measure.notes,
            target_id=target_arc,
            commodity=commodity,
            reduction_fraction=reduction_fraction,
        ),
    )


def effects_for_technology_switch_as_efficiency_change(
    measure: TechnologySwitch,
    *,
    target_unit: str | TargetId,
    commodity: CommodityId,
    delta_fraction: float,
) -> tuple[Effect, ...]:
    """Interpret TechnologySwitch as efficiency change on a unit."""
    return (
        EfficiencyChange(
            name=measure.name,
            notes=measure.notes,
            target_id=target_unit,
            commodity=commodity,
            delta_fraction=delta_fraction,
        ),
    )


def effects_for_efficient_consumption_technology_as_efficiency_change(
    measure: EfficientConsumptionTechnology,
    *,
    target_unit: str | TargetId,
    commodity: CommodityId,
    delta_fraction: float,
) -> tuple[Effect, ...]:
    """Interpret EfficiencyConsumptionTechnology as efficiency change on a unit."""
    return (
        EfficiencyChange(
            name=measure.name,
            notes=measure.notes,
            target_id=target_unit,
            commodity=commodity,
            delta_fraction=delta_fraction,
        ),
    )


def effects_for_waste_heat_recovery_as_recovery_potential(
    measure: WasteHeatRecovery,
    *,
    source_id: str | TargetId,
    sink_id: str | TargetId,
    source_commodity: CommodityId,
    sink_commodity: CommodityId,
    recoverable_load: float,
    coupling_efficiency: float,
) -> tuple[Effect, ...]:
    """Map waste-heat recovery to a source-to-sink recovery potential."""

    return (
        RecoveryPotential(
            name=measure.name,
            notes=measure.notes,
            source_id=source_id,
            sink_id=sink_id,
            source_commodity=source_commodity,
            sink_commodity=sink_commodity,
            recoverable_load=recoverable_load,
            coupling_efficiency=coupling_efficiency,
        ),
    )


def effects_for_centralized_supply_as_capacity_change(
    measure: CentralizedSupply,
    *,
    target_arc: str | TargetId,
    commodity: CommodityId,
    delta_fraction: float,
) -> tuple[Effect, ...]:
    """Map centralized supply to capacity change on an arc."""

    return (
        CapacityChange(
            name=measure.name,
            notes=measure.notes,
            target_id=target_arc,
            commodity=commodity,
            delta_fraction=delta_fraction,
        ),
    )


def effects_for_efficient_supply_technology_as_capacity_change(
    measure: EfficientSupplyTechnology,
    *,
    target_unit: str | TargetId,
    commodity: CommodityId,
    delta_fraction: float,
) -> tuple[Effect, ...]:
    """Map efficient supply technology to capacity change on a unit."""
    return (
        CapacityChange(
            name=measure.name,
            notes=measure.notes,
            target_id=target_unit,
            commodity=commodity,
            delta_fraction=delta_fraction,
        ),
    )


def effects_for_efficient_lubricants_as_efficiency_change(
    measure: EfficientLubricants,
    *,
    target_unit: str | TargetId,
    commodity: CommodityId,
    delta_fraction: float,
) -> tuple[Effect, ...]:
    """Interpret EfficientLubricants as efficiency change on a unit."""
    return (
        EfficiencyChange(
            name=measure.name,
            notes=measure.notes,
            target_id=target_unit,
            commodity=commodity,
            delta_fraction=delta_fraction,
        ),
    )


def effects_for_variable_speed_drive_control_as_efficiency_change(
    measure: VariableSpeedDriveControl,
    *,
    target_unit: str | TargetId,
    commodity: CommodityId,
    delta_fraction: float,
) -> tuple[Effect, ...]:
    """Interpret VariableSpeedDriveControl as efficiency change on a unit."""
    return (
        EfficiencyChange(
            name=measure.name,
            notes=measure.notes,
            target_id=target_unit,
            commodity=commodity,
            delta_fraction=delta_fraction,
        ),
    )


def effects_for_educt_preheating_as_demand_reduction(
    measure: EductPreheating,
    *,
    target_sink: str | TargetId,
    commodity: CommodityId,
    reduction_fraction: float,
) -> tuple[Effect, ...]:
    """Interpret EductPreheating as demand reduction at a process sink."""
    return (
        DemandReduction(
            name=measure.name,
            notes=measure.notes,
            target_id=target_sink,
            commodity=commodity,
            reduction_fraction=reduction_fraction,
        ),
    )


def effects_for_alternative_heat_and_cooling_supply_as_commodity_substitution(
    measure: AlternativeHeatAndCoolingSupply,
    *,
    target_unit: str | TargetId,
    from_commodity: CommodityId,
    to_commodity: CommodityId,
    substitution_fraction: float,
) -> tuple[Effect, ...]:
    """Interpret AlternativeHeatAndCoolingSupply as commodity substitution on a unit."""

    target_id = parse_target_id(target_unit) if isinstance(target_unit, str) else target_unit
    if target_id.kind != "unit":
        raise ValueError("AlternativeHeatAndCoolingSupply target_unit must be a unit target.")

    return (
        CommoditySubstitution(
            name=measure.name,
            notes=measure.notes,
            target_id=target_id,
            from_commodity=from_commodity,
            to_commodity=to_commodity,
            substitution_fraction=substitution_fraction,
        ),
    )


def effects_for_passive_cooling_instead_of_active_as_commodity_substitution(
    measure: PassiveCoolingInsteadOfActive,
    *,
    target_unit: str | TargetId,
    from_commodity: CommodityId,
    to_commodity: CommodityId,
    substitution_fraction: float,
) -> tuple[Effect, ...]:
    """Interpret PassiveCoolingInsteadOfActive as commodity substitution on a unit."""

    target_id = parse_target_id(target_unit) if isinstance(target_unit, str) else target_unit
    if target_id.kind != "unit":
        raise ValueError("PassiveCoolingInsteadOfActive target_unit must be a unit target.")

    return (
        CommoditySubstitution(
            name=measure.name,
            notes=measure.notes,
            target_id=target_id,
            from_commodity=from_commodity,
            to_commodity=to_commodity,
            substitution_fraction=substitution_fraction,
        ),
    )


# ---------------------------------------------------------------------------
# Public mapping entry points
# ---------------------------------------------------------------------------


def effects_for_measure(
    measure: TransformationMeasure,
    **kwargs: object,
) -> tuple[Effect, ...]:
    """Dispatch the mapping for a supported individual measure.

    Parameters
    ----------
    measure:
        Instantiated transformation measure to map.
    **kwargs:
        Measure-specific mapping arguments. The accepted keys depend on the
        concrete measure type.

    Returns
    -------
    tuple[Effect, ...]
        Solver-agnostic effect objects created for the measure.
    """
    if isinstance(measure, ThermalInsulation):
        return effects_for_thermal_insulation_as_demand_reduction(measure, **kwargs)  # type: ignore[arg-type]

    if isinstance(measure, LeakageReduction):
        return effects_for_leakage_reduction_as_loss_reduction(measure, **kwargs)

    if isinstance(measure, TechnologySwitch):
        return effects_for_technology_switch_as_efficiency_change(measure, **kwargs)

    if isinstance(measure, EfficientConsumptionTechnology):
        return effects_for_efficient_consumption_technology_as_efficiency_change(measure, **kwargs)

    if isinstance(measure, PressureOrTemperatureLevelReduction):
        return effects_for_pressure_or_temperature_level_reduction_as_demand_reduction(measure, **kwargs)  # type: ignore[arg-type]
    if isinstance(measure, WasteHeatRecovery):
        return effects_for_waste_heat_recovery_as_recovery_potential(measure, **kwargs)  # type: ignore[arg-type]
    if isinstance(measure, CentralizedSupply):
        return effects_for_centralized_supply_as_capacity_change(measure, **kwargs)  # type: ignore[arg-type]
    if isinstance(measure, EfficientSupplyTechnology):
        return effects_for_efficient_supply_technology_as_capacity_change(measure, **kwargs)  # type: ignore[arg-type]
    if isinstance(measure, EfficientLubricants):
        return effects_for_efficient_lubricants_as_efficiency_change(measure, **kwargs)
    if isinstance(measure, VariableSpeedDriveControl):
        return effects_for_variable_speed_drive_control_as_efficiency_change(measure, **kwargs)
    if isinstance(measure, EductPreheating):
        return effects_for_educt_preheating_as_demand_reduction(measure, **kwargs)
    if isinstance(measure, AlternativeHeatAndCoolingSupply):
        return effects_for_alternative_heat_and_cooling_supply_as_commodity_substitution(measure, **kwargs)
    if isinstance(measure, PassiveCoolingInsteadOfActive):
        return effects_for_passive_cooling_instead_of_active_as_commodity_substitution(measure, **kwargs)
    raise NotImplementedError(f"No effect mapping implemented for {type(measure).__name__}.")


def effects_for_measure_assignment(
    assignment: MeasureAssignment,
) -> tuple[Effect, ...]:
    """Map a formalized measure assignment to solver-agnostic effects."""

    return effects_for_measure(assignment.measure, **assignment.to_mapping_kwargs())


# ---------------------------------------------------------------------------
# Combination and interaction handling
#
# The helpers below operate on already-instantiated measure applications. They
# validate cross-measure constraints and merge selected overlaps to avoid naive
# double counting.
# ---------------------------------------------------------------------------


def effects_for_measure_combination(
    measure_configs: (
        tuple[tuple[TransformationMeasure, dict[str, Any]], ...]
        | tuple[MeasureApplication, ...]
        | tuple[MeasureAssignment, ...]
    ),
) -> tuple[Effect, ...]:
    """Map a small set of measures to effects while honoring known interactions.

    Parameters
    ----------
    measure_configs:
        Either legacy ``(measure, mapping_kwargs)`` tuples,
        :class:`MeasureApplication` objects, or formalized
        :class:`MeasureAssignment` objects. The richer representations allow
        callers to attach graph targets, parameter provenance, and interaction
        context without changing the mapping logic itself.

    This helper is intentionally narrow: it validates ``requires`` and
    ``excludes`` interactions against the selected measure set, combines
    overlapping ``DemandReduction`` effects on the same target and commodity via
    sequential baseline updates instead of naive addition, and appends explicit
    composition metadata for implemented synergies.
    """

    applications = _normalize_measure_applications(measure_configs)
    _validate_measure_selection(applications)

    mapped_effects: list[tuple[TransformationMeasure, tuple[Effect, ...]]] = []
    for application in applications:
        mapped_effects.append((application.measure, effects_for_measure_assignment(application)))

    combined_effects = list(_combine_overlap_effects(mapped_effects, applications))
    combined_effects.extend(_compose_synergy_effects(mapped_effects, applications))
    return tuple(combined_effects)


def _normalize_measure_applications(
    measure_configs: (
        tuple[tuple[TransformationMeasure, dict[str, Any]], ...]
        | tuple[MeasureApplication, ...]
        | tuple[MeasureAssignment, ...]
    ),
) -> tuple[MeasureAssignment, ...]:
    """Normalize supported combination inputs to :class:`MeasureAssignment`.

    This keeps the public API backward compatible while allowing richer context
    information for interaction-aware validation.
    """

    applications: list[MeasureAssignment] = []
    for entry in measure_configs:
        if isinstance(entry, MeasureAssignment):
            applications.append(entry)
            continue

        if isinstance(entry, MeasureApplication):
            applications.append(entry.to_assignment())
            continue

        measure, mapping_kwargs = entry
        interaction_context = _context_from_mapping_kwargs(mapping_kwargs)
        applications.append(
            MeasureAssignment(
                measure=measure,
                parameter_values=_mapping_kwargs_without_interaction_context(mapping_kwargs),
                interaction_context=interaction_context,
            )
        )
    return tuple(applications)


def _mapping_kwargs_without_interaction_context(mapping_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return mapping kwargs with interaction-only context fields removed."""

    return {key: value for key, value in mapping_kwargs.items() if key not in _INTERACTION_CONTEXT_KWARG_NAMES}


def _context_from_mapping_kwargs(mapping_kwargs: dict[str, Any]) -> InteractionContext | None:
    """Build an interaction context from common mapping arguments when possible."""

    target_sink = mapping_kwargs.get("target_sink") or mapping_kwargs.get("sink_id")
    commodity = mapping_kwargs.get("commodity") or mapping_kwargs.get("sink_commodity")
    location_tag = mapping_kwargs.get("location_tag", "")
    if not any((target_sink, commodity, location_tag)):
        return None
    commodity_value = commodity.value if isinstance(commodity, CommodityId) else str(commodity or "")
    return InteractionContext(
        target_id=str(target_sink or ""),
        commodity=commodity_value,
        location_tag=str(location_tag or ""),
    )


def _validate_measure_selection(applications: tuple[MeasureAssignment, ...]) -> None:
    """Validate ``requires`` and ``excludes`` rules for selected applications."""

    selected_types = {type(application.measure) for application in applications}

    for measure_type in selected_types:
        for required_type, interaction in _missing_prerequisites_for(measure_type, selected_types):
            raise MeasureInteractionError(
                f"{measure_type.__name__} requires {required_type.__name__} "
                f"according to the interaction catalog: {interaction.description}"
            )

    for idx, first in enumerate(applications):
        for second in applications[idx + 1 :]:
            interaction = find_interaction(type(first.measure), type(second.measure))
            if (
                interaction is not None
                and interaction.kind == InteractionKind.EXCLUDES
                and _interaction_applies_in_context(interaction, first.interaction_context, second.interaction_context)
            ):
                raise MeasureInteractionError(
                    f"{type(first.measure).__name__} cannot be selected together with "
                    f"{type(second.measure).__name__}: "
                    f"{interaction.description}"
                )


def _missing_prerequisites_for(
    measure_type: type[TransformationMeasure],
    selected_types: set[type[TransformationMeasure]],
) -> tuple[tuple[type[TransformationMeasure], MeasureInteraction], ...]:
    missing: list[tuple[type[TransformationMeasure], MeasureInteraction]] = []
    for interaction in MEASURE_INTERACTION_CATALOG:
        if interaction.kind != InteractionKind.REQUIRES:
            continue
        prerequisite = interaction.prerequisite
        dependent = interaction.dependent
        if dependent is measure_type and prerequisite is not None and prerequisite not in selected_types:
            missing.append((prerequisite, interaction))
    return tuple(missing)


def _combine_overlap_effects(
    mapped_effects: list[tuple[TransformationMeasure, tuple[Effect, ...]]],
    applications: tuple[MeasureAssignment, ...],
) -> tuple[Effect, ...]:
    """Merge overlapping effects when a cataloged overlap applies in context."""

    combined: list[Effect] = []
    consumed_indices: set[int] = set()

    for idx, (measure, effects) in enumerate(mapped_effects):
        if idx in consumed_indices:
            continue

        overlap_partner_index = _find_overlap_partner(
            idx,
            measure,
            effects,
            mapped_effects,
            applications,
            consumed_indices,
        )
        if overlap_partner_index is None:
            combined.extend(effects)
            continue

        partner_measure, partner_effects = mapped_effects[overlap_partner_index]
        combined.extend(_merge_effect_pair(measure, effects, partner_measure, partner_effects))
        consumed_indices.add(overlap_partner_index)

    return tuple(combined)


def _find_overlap_partner(
    idx: int,
    measure: TransformationMeasure,
    effects: tuple[Effect, ...],
    mapped_effects: list[tuple[TransformationMeasure, tuple[Effect, ...]]],
    applications: tuple[MeasureAssignment, ...],
    consumed_indices: set[int],
) -> int | None:
    """Find the next partner whose overlap interaction should be merged."""

    for partner_index in range(idx + 1, len(mapped_effects)):
        if partner_index in consumed_indices:
            continue

        partner_measure, partner_effects = mapped_effects[partner_index]
        interaction = find_interaction(type(measure), type(partner_measure))
        if interaction is None or interaction.kind != InteractionKind.OVERLAP:
            continue
        if not _interaction_applies_in_context(
            interaction,
            applications[idx].interaction_context,
            applications[partner_index].interaction_context,
        ):
            continue
        if _can_merge_demand_reduction_pair(effects, partner_effects):
            return partner_index
    return None


def _can_merge_demand_reduction_pair(
    left_effects: tuple[Effect, ...],
    right_effects: tuple[Effect, ...],
) -> bool:
    """Return whether two effect tuples can be merged as one overlap effect."""

    if len(left_effects) != 1 or len(right_effects) != 1:
        return False
    left = left_effects[0]
    right = right_effects[0]
    return (
        isinstance(left, DemandReduction)
        and isinstance(right, DemandReduction)
        and left.target_id == right.target_id
        and left.commodity == right.commodity
    )


def _merge_effect_pair(
    left_measure: TransformationMeasure,
    left_effects: tuple[Effect, ...],
    right_measure: TransformationMeasure,
    right_effects: tuple[Effect, ...],
) -> tuple[Effect, ...]:
    """Merge a compatible effect pair into a single combined representation."""

    left = left_effects[0]
    right = right_effects[0]

    if isinstance(left, DemandReduction) and isinstance(right, DemandReduction):
        combined_fraction = 1.0 - (1.0 - left.reduction_fraction) * (1.0 - right.reduction_fraction)
        return (
            replace(
                left,
                name=f"{left_measure.name} + {right_measure.name}",
                notes=_join_notes(
                    left.notes,
                    right.notes,
                    "Combined with sequential baseline updates due to an overlap interaction.",
                ),
                reduction_fraction=combined_fraction,
            ),
        )

    return left_effects + right_effects


def _compose_synergy_effects(
    mapped_effects: list[tuple[TransformationMeasure, tuple[Effect, ...]]],
    applications: tuple[MeasureAssignment, ...],
) -> tuple[Effect, ...]:
    """Create explicit composition metadata for implemented synergies."""

    synergy_effects: list[Effect] = []
    for idx, (measure, effects) in enumerate(mapped_effects):
        for partner_index in range(idx + 1, len(mapped_effects)):
            partner_measure, partner_effects = mapped_effects[partner_index]
            interaction = find_interaction(type(measure), type(partner_measure))
            if interaction is None or interaction.kind != InteractionKind.SYNERGY:
                continue
            if composition_rule_for_interaction(interaction) is None:
                continue
            if not _interaction_applies_in_context(
                interaction,
                applications[idx].interaction_context,
                applications[partner_index].interaction_context,
            ):
                continue
            synergy_effects.extend(
                _compose_synergy_pair(
                    measure,
                    effects,
                    partner_measure,
                    partner_effects,
                    interaction,
                )
            )
    return tuple(synergy_effects)


def _compose_synergy_pair(
    left_measure: TransformationMeasure,
    left_effects: tuple[Effect, ...],
    right_measure: TransformationMeasure,
    right_effects: tuple[Effect, ...],
    interaction: MeasureInteraction,
) -> tuple[Effect, ...]:
    """Dispatch implemented pair-specific synergy composition."""

    if frozenset({type(left_measure), type(right_measure)}) == frozenset({WasteHeatRecovery, EductPreheating}):
        return _compose_waste_heat_recovery_educt_preheating_synergy(
            left_measure,
            left_effects,
            right_measure,
            right_effects,
            interaction,
        )
    return ()


def _compose_waste_heat_recovery_educt_preheating_synergy(
    left_measure: TransformationMeasure,
    left_effects: tuple[Effect, ...],
    right_measure: TransformationMeasure,
    right_effects: tuple[Effect, ...],
    interaction: MeasureInteraction,
) -> tuple[Effect, ...]:
    """Link compatible recovery and preheating effects with structured metadata."""

    rule = composition_rule_for_interaction(interaction)
    if rule is None:
        return ()

    if isinstance(left_measure, WasteHeatRecovery):
        recovery_measure = left_measure
        recovery_effects = left_effects
        demand_measure = right_measure
        demand_effects = right_effects
    else:
        recovery_measure = right_measure
        recovery_effects = right_effects
        demand_measure = left_measure
        demand_effects = left_effects

    recovery = _first_effect_of_type(recovery_effects, RecoveryPotential)
    demand_reduction = _first_effect_of_type(demand_effects, DemandReduction)
    if not isinstance(recovery, RecoveryPotential) or not isinstance(demand_reduction, DemandReduction):
        return ()

    if recovery.sink_id != demand_reduction.target_id:
        return ()
    if recovery.sink_commodity != demand_reduction.commodity:
        return ()

    return (
        HeatRecoveryDemandCoupling(
            name=f"{recovery_measure.name} + {demand_measure.name}",
            notes=_join_notes(
                recovery.notes,
                demand_reduction.notes,
                f"Synergy composition: {interaction.description}",
            ),
            source_id=recovery.source_id,
            demand_sink_id=demand_reduction.target_id,
            source_commodity=recovery.source_commodity,
            demand_commodity=demand_reduction.commodity,
            recoverable_load=recovery.recoverable_load,
            coupling_efficiency=recovery.coupling_efficiency,
            demand_reduction_fraction=demand_reduction.reduction_fraction,
            recovery_effect_name=recovery.name,
            demand_effect_name=demand_reduction.name,
            participating_measures=(type(recovery_measure).__name__, type(demand_measure).__name__),
            strategy=rule.strategy,
        ),
    )


def _first_effect_of_type(
    effects: tuple[Effect, ...],
    effect_type: type[Effect],
) -> Effect | None:
    """Return the first effect matching the requested type."""

    for effect in effects:
        if isinstance(effect, effect_type):
            return effect
    return None


def _join_notes(*parts: str) -> str:
    """Join non-empty note fragments into one sentence-like string."""

    return " ".join(part for part in parts if part.strip())


def _interaction_applies_in_context(
    interaction: MeasureInteraction,
    left_context: InteractionContext | None,
    right_context: InteractionContext | None,
) -> bool:
    """Return whether an interaction should be considered active in context.

    The current prototype uses a conservative fallback:

    - if one side has no explicit context, the interaction is assumed to apply
    - otherwise the contexts must overlap according to
      :meth:`InteractionContext.overlaps_with`
    - for technical and decision interactions, overlapping contexts are needed
    - for topological interactions, the same overlap helper is reused for now
    """

    if left_context is None or right_context is None:
        return True
    if interaction.scope in {
        InteractionScope.TECHNICAL,
        InteractionScope.DECISION,
        InteractionScope.TOPOLOGICAL,
    }:
        return left_context.overlaps_with(right_context)
    return True
