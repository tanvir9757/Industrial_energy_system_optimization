ETA Measures
============

This repository models abstract transformation measures as Python classes so they can be structured consistently and
visualized as a UML class diagram in VS Code.

The current model is based on the prioritized measures from
``table_260408_massnahmen.xlsx`` and supports two goals:

- simplification and generalization of transformation measures into a reusable selection catalog
- extension of the base data model with classes and parameters so future measures can be integrated systematically


Project Structure
=================

- ``eta_measures/model.py`` contains shared enums, abstract base classes, and concrete measure classes
- ``eta_measures/catalog.py`` contains the catalog instances for the currently modeled measures
- ``eta_measures/interactions.py`` contains example interaction types and a curated set of measure-to-measure interactions
- ``docs/transformation_measures.puml`` contains the PlantUML source for the class diagram


Modeled Measures
================

The current catalog contains:

- 13 included measures

Measures marked as ``optional``, ``nein``, or explicitly out of scope in the Excel source were not modeled as concrete classes.


Open The UML In VS Code
=======================

1. Install a PlantUML extension in VS Code, for example ``jebbs.plantuml``.
2. Open ``docs/transformation_measures.puml``.
3. Start the PlantUML preview in VS Code to render the class diagram.

If you extend the Python model, update ``eta_measures/model.py`` and
``docs/transformation_measures.puml`` together.

Rendered Class Diagram
======================

The current rendered class diagram is available in ``docs/transformation_measures.svg``.

.. image:: docs/transformation_measures.svg
   :alt: UML class diagram of the transformation measures model
   :width: 100%


How To Read The UML
===================

The PlantUML renderer uses small type markers in the class diagram:

- ``A`` = abstract class
- ``C`` = concrete class
- ``E`` = enumeration (fixed list of allowed values)

In this repository, the enumerations define the fixed category values used by
the measure model:

- ``InclusionStatus``: inclusion state of a measure in the curated catalog
- ``MeasureSource``: origin of the measure, for example workshop, previous project, or measure catalog
- ``SystemLevel``: classification into ``process`` or ``site``
- ``ResourceType``: affected resource such as electricity, compressed air, heat, cold, material, or multi-utility
- ``LeverType``: type of intervention, for example technology, control, infrastructure, or operation
- ``InterventionType``: main effect of the measure, namely reduction, reuse, recovery, or substitution

The abstract class ``TransformationMeasure`` contains the metadata shared by all
concrete measure classes:

- ``name``: display name of the measure
- ``description``: short textual explanation of the measure
- ``inclusion_status``: whether the measure is included in the curated set
- ``sources``: origin of the measure according to the source material
- ``system_level``: assignment to process or site level, derived from the abstract parent class
- ``intervention_type``: main transformation logic, derived from the abstract parent class
- ``levers``: technical or organizational lever through which the measure acts
- ``affected_resources``: resources influenced by the measure
- ``touches_core_process``: whether the measure changes the core production process
- ``model_parameters``: parameters needed for later modeling or evaluation
- ``notes``: interpretation notes and context from the source Excel

``TransformationMeasure`` currently contains attributes but no operations
(methods), because the model is used primarily as a structured domain and
catalog description rather than as behavior-heavy business logic. The abstract
reduction, reuse, recovery, and substitution branches keep the model open for
future measure-specific methods without changing the catalog structure.


Modeling Interactions Between Measures
======================================

The repository includes an interaction layer in
``eta_measures/interactions.py`` to represent dependencies between measures
before those dependencies are translated into model behavior.

At a high level, the workflow is:

- ``model.py`` defines the available measure types
- ``catalog.py`` selects the measures currently included in the repository
- ``interactions.py`` records pairwise relationships between those measures
- ``effect_mapping.py`` translates individual measures or measure combinations
  into solver-agnostic effects

Each ``MeasureInteraction`` links two measure classes and stores:

- ``kind``: whether the relation is a synergy, overlap, requirement, or exclusion
- ``scope``: whether the relation is mainly technical, topological, or decision-related
- ``description``: a short domain explanation of the interaction
- ``implications``: modeling notes for later effect-mapping or optimization work
- ``evidence_level``: how strong the current domain confidence is, for example
  ``hypothesis``, ``plausible``, or ``validated``
- ``implementation_intent``: how the interaction is expected to be handled
  downstream, for example as documentation, validation, effect mapping, or a
  dedicated constraint

For ``requires`` interactions, the declaration order is meaningful:
``left`` is interpreted as the prerequisite and ``right`` as the dependent
measure that needs it.

The curated ``MEASURE_INTERACTION_CATALOG`` is intentionally small and can be
extended incrementally as more process knowledge is formalized.

The additional metadata fields are intended to support incremental development:

- ``evidence_level`` helps distinguish stable domain knowledge from open
  hypotheses that still need discussion or validation
- ``implementation_intent`` helps separate interactions that should remain
  descriptive from those that should later influence mapping or constraint logic

This is particularly useful when multiple contributors work on the repository
in parallel. The catalog can already record candidate interactions, while the
intended downstream use remains explicit.

For concrete applications, the mapping layer can also attach an
``InteractionContext``. This context narrows the applicability of an
interaction to a specific sink, commodity, or location tag instead of treating
the relationship as globally active. This distinction is important because many
interactions are local. An ``overlap`` may be valid for two measures acting on
the same demand path, but not for the same measure types applied to unrelated
parts of the system.

Example
-------

Consider the pair ``ThermalInsulation`` and
``PressureOrTemperatureLevelReduction``:

1. ``model.py`` describes both measure types and their metadata.
2. ``catalog.py`` may include both types in the curated selection.
3. ``interactions.py`` records an ``overlap`` interaction for the pair.
4. ``effect_mapping.py`` can then convert the pair into a combined model
   response instead of applying both effects independently.

Without interaction handling, both reductions could be added naively. With the
current prototype, an ``overlap`` can instead trigger a sequential baseline
update and thereby avoid double counting.

For the documented ``WasteHeatRecovery`` + ``EductPreheating`` synergy, the
combination mapper now keeps the individual ``RecoveryPotential`` and
``DemandReduction`` effects and appends a ``HeatRecoveryDemandCoupling`` effect
when both effects share the same sink and commodity. This gives downstream model
builders explicit coupling metadata without hard-coding solver equations in the
catalog layer.

Typical Interaction Kinds
-------------------------

- ``synergy``: the combination unlocks an additional benefit
- ``overlap``: both measures act on the same loss or demand path
- ``requires``: one measure depends on the presence of another
- ``excludes``: two measures should not be active in the same application context

Typical interaction metadata combinations are:

- ``plausible`` + ``effect_mapping``: credible enough to influence combined
  effects directly
- ``plausible`` + ``validation``: credible enough to be enforced as a
  consistency check, but not yet strong enough to change effect logic
- ``hypothesis`` + ``constraint``: promising modeling candidate that should be
  reviewed before it becomes a formal model constraint

Illustrative examples from the current catalog are:

- ``WasteHeatRecovery`` + ``EductPreheating`` -> ``synergy``
- ``ThermalInsulation`` + ``PressureOrTemperatureLevelReduction`` -> ``overlap``
- ``CentralizedSupply`` -> ``WasteHeatRecovery`` -> ``requires``
- ``PassiveCoolingInsteadOfActive`` + ``WasteHeatRecovery`` -> ``excludes``

Current Implementation Scope
----------------------------

The current implementation is intentionally modest:

- the interaction catalog is still small and curated manually
- only some measures currently have explicit effect mappings
- combination mapping in ``effect_mapping.py`` is still a prototype layer, not a
  full optimization formulation
- implemented synergies are emitted as structured metadata effects; the
  downstream model builder still owns the final constraints

This repository is intended to provide a structured bridge between domain
understanding and later mathematical modeling, while keeping the logic
readable, testable, and straightforward to review with domain experts.


Development
===========

Install the local environment with Poetry::

    poetry sync

Run a quick import check::

    python -c "from eta_measures import TRANSFORMATION_MEASURE_CATALOG; print(len(TRANSFORMATION_MEASURE_CATALOG))"

Run tests::

    poetry run pytest
