# Chemical brownfield case: execution readiness

## Purpose

This document prepares the anonymised chemical-industry application without
presenting synthetic-test values as site results. It is the handover between the
five-phase planning methodology, the use-case implementation, and the future
case-study and results sections of the manuscript.

## Confirmed application scope

- The planning task concerns a brownfield industrial site and a defined subset
  of its processes and energy-supply infrastructure.
- The model supports an investment decision at the beginning of the selected
  assessment horizon. It does not determine a time-sequenced transformation
  pathway.
- Production scheduling, product flows, and non-energy process optimisation are
  outside the scope.
- The reference configuration excludes the selected close-to-process
  modifications. The extended configuration represents only modifications whose
  effects, costs, feasibility conditions, and interactions are sufficiently
  characterised.

## Initial process-modification cases

### Furnace insulation

- **Affected unit:** electrically heated curing furnace downstream of the
  polymerisation step.
- **Expected effect:** lower electricity demand and lower surface heat loss;
  the latter can reduce the heat available for recovery.
- **Decision treatment:** selectable only after the investment cost, demand
  reduction, and interaction with heat recovery are confirmed.

### Surface-heat recovery from furnace to polymerisation basin

- **Affected units:** curing furnace and polymerisation basin.
- **Expected effect:** recovered surface heat can offset part of the thermal
  demand at the basin, while extraction and transfer equipment increase
  electricity demand.
- **Enabling infrastructure:** air extraction, transfer equipment, heat
  exchanger, and piping.
- **Decision treatment:** selectable only after source--sink feasibility,
  heat-transfer capacity, operating compatibility, cost, and interaction with
  insulation are confirmed.

## Data and engineering decisions still required

| Topic | Required for | Current status |
| --- | --- | --- |
| System boundary, assessment horizon, objective, time resolution | Case-specific planning and modelling brief | To confirm |
| Furnace load profile, energy demand, temperatures, and operating periods | Insulation and heat-recovery effects | Pending site data |
| Polymerisation-basin demand and temperature requirements | Heat-recovery source--sink feasibility | Pending site data |
| Recovery concept and transfer losses | Model representation and constraints | Pending technical definition |
| Investment costs and operating implications | Investment decision and objective | Preliminary estimates only |
| Interaction rule between insulation and heat recovery | Conditional model formulation | To confirm |
| Energy prices, carbon factors, and supply-system data | Common reference and extended models | Pending case dataset |

## Required execution record

The case application must retain the following records:

1. planning and modelling brief, including all scope restrictions;
2. candidate pool, pre-screen result, exclusions, and deferred candidates;
3. completed case cards and model-change specifications for each retained
   modification;
4. parameter provenance, assumptions, and unresolved information;
5. reference and extended model configurations under identical settings;
6. feasibility, energy-balance, and interaction-logic checks;
7. comparison of results, implementation prerequisites, and remaining data
   needs.

## Link to manuscript sections

- **Chapter 3:** explains the general procedure and its DSRM framing.
- **Chapter 4:** will document this case, its boundary, data basis, selected
  modifications, model configurations, and application of all five phases.
- **Chapter 5:** will compare the verified reference and extended results and
  discuss applicability, traceability, potential decision relevance, and
  limitations.

Do not write numerical results into the manuscript until the site dataset,
technical conditions, and reproducible model runs have been reviewed.
