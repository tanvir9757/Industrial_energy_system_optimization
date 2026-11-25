"""Curated catalog of the currently included transformation measures.

The classes in ``eta_measures.model`` define the data model and the available
measure types. This module instantiates the concrete set of measures that is
currently included according to the source Excel and makes that set available as
``TRANSFORMATION_MEASURE_CATALOG``.

Use this module when you need the selected measures as data, for example for
iteration, filtering, export, or UML-related processing.
"""

from __future__ import annotations

from eta_measures.model import (
    AlternativeHeatAndCoolingSupply,
    CentralizedSupply,
    EductPreheating,
    EfficientConsumptionTechnology,
    EfficientLubricants,
    EfficientSupplyTechnology,
    LeakageReduction,
    PassiveCoolingInsteadOfActive,
    PressureOrTemperatureLevelReduction,
    TechnologySwitch,
    ThermalInsulation,
    TransformationMeasure,
    VariableSpeedDriveControl,
    WasteHeatRecovery,
)


TRANSFORMATION_MEASURE_CATALOG: tuple[TransformationMeasure, ...] = (
    # Included process- and site-level measures from the current prioritization.
    EfficientLubricants(),
    LeakageReduction(),
    VariableSpeedDriveControl(),
    WasteHeatRecovery(),
    ThermalInsulation(),
    EductPreheating(),
    AlternativeHeatAndCoolingSupply(),
    EfficientSupplyTechnology(),
    EfficientConsumptionTechnology(),
    TechnologySwitch(),
    PressureOrTemperatureLevelReduction(),
    PassiveCoolingInsteadOfActive(),
    CentralizedSupply(),
)
