"""Domain model for abstract transformation measures.

This module defines the reusable class structure for the repository:

- enums for the shared classification dimensions
- abstract base classes for process- and site-level measures
- concrete classes for the included transformation measures

Use this module when you want to understand or extend the data model itself.
Use ``eta_measures.catalog`` when you need the current curated set of measure
instances that should appear in analysis or UML views.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class InclusionStatus(StrEnum):
    INCLUDED = "included"


class MeasureSource(StrEnum):
    WORKSHOP = "workshop"
    PREVIOUS_PROJECT = "previous_project"
    MEASURE_CATALOG = "measure_catalog"


class SystemLevel(StrEnum):
    PROCESS = "process"
    SITE = "site"


class ResourceType(StrEnum):
    ELECTRICITY = "electricity"
    COMPRESSED_AIR = "compressed_air"
    HEAT = "heat"
    COLD = "cold"
    MATERIAL = "material"
    MULTI_UTILITY = "multi_utility"


class LeverType(StrEnum):
    TECHNOLOGY = "technology"
    CONTROL = "control"
    INFRASTRUCTURE = "infrastructure"
    OPERATION = "operation"


class InterventionType(StrEnum):
    REDUCTION = "reduction"
    REUSE = "reuse"
    RECOVERY = "recovery"
    SUBSTITUTION = "substitution"


@dataclass(slots=True, kw_only=True)
class TransformationMeasure:
    """Common base class for all modeled transformation measures."""

    name: str
    description: str
    inclusion_status: InclusionStatus
    sources: tuple[MeasureSource, ...]
    system_level: SystemLevel
    intervention_type: InterventionType
    levers: tuple[LeverType, ...]
    affected_resources: tuple[ResourceType, ...]
    touches_core_process: bool = False
    model_parameters: tuple[str, ...] = field(default_factory=tuple)
    notes: str = ""


@dataclass(slots=True, kw_only=True)
class ProcessMeasure(TransformationMeasure):
    """Measure that is primarily assigned to the process level."""

    system_level: SystemLevel = SystemLevel.PROCESS


@dataclass(slots=True, kw_only=True)
class SiteMeasure(TransformationMeasure):
    """Measure that is primarily assigned to the site or infrastructure level."""

    system_level: SystemLevel = SystemLevel.SITE


@dataclass(slots=True, kw_only=True)
class ProcessReductionMeasure(ProcessMeasure):
    """Process measure whose main effect is a reduction of demand or losses."""

    intervention_type: InterventionType = InterventionType.REDUCTION


@dataclass(slots=True, kw_only=True)
class ProcessReuseMeasure(ProcessMeasure):
    """Process measure that reuses already invested energy within the process."""

    intervention_type: InterventionType = InterventionType.REUSE


@dataclass(slots=True, kw_only=True)
class ProcessRecoveryMeasure(ProcessMeasure):
    """Process measure that recovers liberated energy from the process."""

    intervention_type: InterventionType = InterventionType.RECOVERY


@dataclass(slots=True, kw_only=True)
class ProcessSubstitutionMeasure(ProcessMeasure):
    """Process measure that substitutes a technology or energy carrier."""

    intervention_type: InterventionType = InterventionType.SUBSTITUTION


@dataclass(slots=True, kw_only=True)
class SiteReductionMeasure(SiteMeasure):
    """Site-level measure whose main effect is a reduction of demand or losses."""

    intervention_type: InterventionType = InterventionType.REDUCTION


@dataclass(slots=True, kw_only=True)
class SiteReuseMeasure(SiteMeasure):
    """Site-level measure that reuses already invested energy within the site."""

    intervention_type: InterventionType = InterventionType.REUSE


@dataclass(slots=True, kw_only=True)
class SiteRecoveryMeasure(SiteMeasure):
    """Site-level measure that recovers liberated energy from the site."""

    intervention_type: InterventionType = InterventionType.RECOVERY


@dataclass(slots=True, kw_only=True)
class SiteSubstitutionMeasure(SiteMeasure):
    """Site-level measure that substitutes a supply concept or energy carrier."""

    intervention_type: InterventionType = InterventionType.SUBSTITUTION


@dataclass(slots=True, kw_only=True)
class EfficientLubricants(ProcessReductionMeasure):
    name: str = "Effiziente Schmierstoffe"
    description: str = "Reduziert Reibungsverluste in prozessnahen Aggregaten."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.WORKSHOP,)
    levers: tuple[LeverType, ...] = (LeverType.TECHNOLOGY,)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.ELECTRICITY, ResourceType.MATERIAL)
    model_parameters: tuple[str, ...] = ("friction_coefficient", "lubricant_type", "maintenance_interval")


@dataclass(slots=True, kw_only=True)
class ThermalInsulation(ProcessReductionMeasure):
    name: str = "Wärmedämmung"
    description: str = "Senkt thermische Verluste an Öfen, Pools oder Leitungen."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.PREVIOUS_PROJECT,)
    levers: tuple[LeverType, ...] = (LeverType.INFRASTRUCTURE, LeverType.TECHNOLOGY)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.HEAT,)
    model_parameters: tuple[str, ...] = ("insulation_material", "thermal_conductivity", "surface_area")
    notes: str = "Beispiele aus der Excel: Schäumöfen und Poolabdeckung."

    def evaluate(self, parameters: dict) -> dict:
        """Evaluate a pipe or process insulation case using the calculation layer.

        This is an engineering estimate, not an MILP investment decision.
        JSON/file parsing remains outside the domain model.
        """
        from eta_measures.effects.calculation.insulation import evaluate_insulation

        return evaluate_insulation(parameters)


@dataclass(slots=True, kw_only=True)
class EfficientConsumptionTechnology(ProcessReductionMeasure):
    name: str = "Effizientere Technologie (Abnahme)"
    description: str = "Ersetzt verlustbehaftete Verbraucher durch effizientere Abnehmertechnologien."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.PREVIOUS_PROJECT,)
    levers: tuple[LeverType, ...] = (LeverType.TECHNOLOGY,)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.MULTI_UTILITY,)
    model_parameters: tuple[str, ...] = ("nominal_efficiency", "load_profile", "pressure_drop")
    notes: str = "Beispiel aus der Excel: verlustarme Armaturen."


@dataclass(slots=True, kw_only=True)
class TechnologySwitch(ProcessSubstitutionMeasure):
    name: str = "Technologiewechsel"
    description: str = "Substituiert einen Prozess oder Energieträger durch ein alternatives Technologiekonzept."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.PREVIOUS_PROJECT,)
    levers: tuple[LeverType, ...] = (LeverType.TECHNOLOGY,)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.MULTI_UTILITY,)
    touches_core_process: bool = True
    model_parameters: tuple[str, ...] = ("reference_technology", "target_technology", "conversion_efficiency")
    notes: str = "Als Substitution eingeordnet, z. B. beim Wechsel von Gas auf Strom oder bei KWK-Konzepten."


@dataclass(slots=True, kw_only=True)
class LeakageReduction(SiteReductionMeasure):
    name: str = "Leckagen reduzieren"
    description: str = "Minimiert Verluste in verteilten Mediennetzen wie Druckluft oder Wärme."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.WORKSHOP,)
    levers: tuple[LeverType, ...] = (LeverType.INFRASTRUCTURE, LeverType.OPERATION)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.COMPRESSED_AIR, ResourceType.HEAT)
    model_parameters: tuple[str, ...] = ("leakage_rate", "network_length", "repair_cost")


@dataclass(slots=True, kw_only=True)
class VariableSpeedDriveControl(SiteReductionMeasure):
    name: str = "Frequenzumrichter und Drehzahlsteuerung"
    description: str = "Passt die Leistung von Turbomaschinen an den Bedarf an."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.WORKSHOP,)
    levers: tuple[LeverType, ...] = (LeverType.CONTROL, LeverType.TECHNOLOGY)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.ELECTRICITY, ResourceType.MULTI_UTILITY)
    model_parameters: tuple[str, ...] = ("speed_range", "part_load_efficiency", "pump_or_fan_curve")
    notes: str = "Die Excel verweist explizit auf Pumpen und weitere Turbomaschinen."


@dataclass(slots=True, kw_only=True)
class WasteHeatRecovery(SiteRecoveryMeasure):
    name: str = "Rückströme nutzen"
    description: str = "Koppelt Reststoff- oder Energieströme an neue Senken."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.WORKSHOP, MeasureSource.PREVIOUS_PROJECT)
    levers: tuple[LeverType, ...] = (LeverType.INFRASTRUCTURE, LeverType.TECHNOLOGY)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.HEAT, ResourceType.COLD, ResourceType.MULTI_UTILITY)
    model_parameters: tuple[str, ...] = ("source_temperature", "sink_temperature", "recoverable_load", "heat_pump_cop")
    notes: str = "Abstraktion für Wärmepumpe, Umleitung oder thermische Vernetzung."


@dataclass(slots=True, kw_only=True)
class EductPreheating(ProcessReductionMeasure):
    name: str = "Eduktvorwärmung"
    description: str = "Verbessert den Prozess durch Vorwärmung mit vorhandenen Energiequellen."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.PREVIOUS_PROJECT,)
    levers: tuple[LeverType, ...] = (LeverType.INFRASTRUCTURE, LeverType.CONTROL)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.HEAT,)
    model_parameters: tuple[str, ...] = ("preheat_temperature", "residence_time", "coupling_efficiency")
    touches_core_process: bool = True
    notes: str = "In der Excel gemeinsam mit Abwärmenutzung kategorisiert."


@dataclass(slots=True, kw_only=True)
class AlternativeHeatAndCoolingSupply(SiteSubstitutionMeasure):
    name: str = "Alternative Wärme- und Kälteversorgung"
    description: str = "Substituiert die bestehende Wärme- oder Kälteversorgung durch ein alternatives Konzept."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.PREVIOUS_PROJECT,)
    levers: tuple[LeverType, ...] = (LeverType.INFRASTRUCTURE, LeverType.TECHNOLOGY)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.HEAT, ResourceType.COLD)
    model_parameters: tuple[str, ...] = ("supply_temperature", "generation_efficiency", "emission_factor")
    notes: str = "Als Substitution eingeordnet, wenn die Maßnahme z. B. Gas durch Strom oder ein anderes Versorgungskonzept ersetzt."


@dataclass(slots=True, kw_only=True)
class EfficientSupplyTechnology(SiteReductionMeasure):
    name: str = "Effizientere Technologie (Erzeugung)"
    description: str = "Steigert die Effizienz auf der Erzeugungsseite von Medien."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.PREVIOUS_PROJECT,)
    levers: tuple[LeverType, ...] = (LeverType.TECHNOLOGY,)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.MULTI_UTILITY,)
    model_parameters: tuple[str, ...] = ("generation_efficiency", "standby_losses", "sizing_factor")


@dataclass(slots=True, kw_only=True)
class PressureOrTemperatureLevelReduction(SiteReductionMeasure):
    name: str = "Reduzierung Betriebsdruck oder Temperaturniveau"
    description: str = "Senkt Zielniveaus in der Versorgung auf das technisch notwendige Minimum."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.MEASURE_CATALOG,)
    levers: tuple[LeverType, ...] = (LeverType.CONTROL, LeverType.OPERATION)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.COMPRESSED_AIR, ResourceType.HEAT, ResourceType.COLD)
    model_parameters: tuple[str, ...] = ("setpoint_before", "setpoint_after", "quality_constraint")


@dataclass(slots=True, kw_only=True)
class PassiveCoolingInsteadOfActive(SiteSubstitutionMeasure):
    name: str = "Passive statt aktive Kühlung"
    description: str = "Substituiert aktive Kälteerzeugung durch freie oder passive Kühlung."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.MEASURE_CATALOG,)
    levers: tuple[LeverType, ...] = (LeverType.INFRASTRUCTURE, LeverType.CONTROL)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.COLD, ResourceType.ELECTRICITY)
    model_parameters: tuple[str, ...] = ("ambient_temperature_limit", "cooling_load", "free_cooling_hours")


@dataclass(slots=True, kw_only=True)
class CentralizedSupply(SiteReductionMeasure):
    name: str = "Zentralisierte Versorgung"
    description: str = "Bündelt dezentrale Versorgung in einer gemeinsam optimierbaren Infrastruktur."
    inclusion_status: InclusionStatus = InclusionStatus.INCLUDED
    sources: tuple[MeasureSource, ...] = (MeasureSource.MEASURE_CATALOG,)
    levers: tuple[LeverType, ...] = (LeverType.INFRASTRUCTURE,)
    affected_resources: tuple[ResourceType, ...] = (ResourceType.HEAT, ResourceType.COLD, ResourceType.COMPRESSED_AIR)
    model_parameters: tuple[str, ...] = ("network_topology", "distribution_losses", "diversity_factor")
    notes: str = "Die Excel nennt thermische Vernetzung als Beispiel."
