# Measure-to-model interface for the SES use case

## Purpose

This document defines the initial, testable interface between `eta-measures`,
the existing `eta-components` optimisation basis, and the SES use-case
repository. It supports implementation work only. It does not establish the
physical, economic, or operational validity of a future chemical-industry case.

## Responsibilities

`eta-measures` describes a candidate modification independently of a solver. A
description identifies the affected graph location, the energy-related effect,
the required infrastructure, cost fields, and known interactions.

`eta-components` provides the optimisation-system API, variables, constraints,
and objective formulation. It does not infer physical effects or interaction
rules from a modification name.

The SES use-case repository binds these layers for one planning task. It
supplies the case-specific parameters, decides whether a modification is fixed
or selectable, creates the conditional mathematical formulation, and records
the comparison between the reference and extended configurations.

## Minimum input contract

Each selectable modification requires the following information before it can
enter the extended model:

| Field | Role in the extended model |
| --- | --- |
| Stable modification identifier and target ID | Binds the modification to a concrete model location. |
| Energy-related effect | Changes a demand, available heat, efficiency, capacity, or connection. |
| Time representation | Defines the relevant profile or constant value. |
| Investment and operating effects | Enter the objective where represented. |
| Enabling infrastructure | Defines additional equipment or connections. |
| Interaction rule | Defines overlap, dependency, mutual exclusion, or changed effect magnitude. |
| Decision treatment | States whether the modification is fixed, selectable, or deferred. |
| Provenance and limitations | Keeps assumptions and missing information visible. |

## Synthetic furnace demonstrator

The initial demonstrator implements two selectable close-to-process
modifications with deliberately synthetic parameters:

| Modification | eta-measures description | Conditional model representation |
| --- | --- | --- |
| Furnace insulation | Demand reduction at `sink:furnace_electricity` | Binary investment reduces furnace electricity demand and investment cost enters the objective. |
| Surface-heat recovery | Recovery potential from `unit:furnace_surface` to `sink:polymerisation_steam` | Binary investment enables a recovered-heat flow that offsets steam demand and adds transfer electricity and investment cost. |

The interaction is explicit: insulation reduces the available surface heat and
therefore reduces the upper bound of the recovery flow. The synthetic model
does not assume that the modifications are mutually exclusive. It tests all
four combinations and lets the extended configuration choose eligible options.
The current ``warm_water`` source commodity is a generic low-temperature-heat
placeholder required by the versioned interface; it does not prescribe the
physical heat-transfer medium for the later case study.

## Case-study transition

The chemical-industry application may replace the synthetic values only after
the physical calculation rules, parameters, data provenance, technical
feasibility conditions, costs, and interaction logic have been recorded. The
use-case layer must not silently convert incomplete information into modelled
facts.
