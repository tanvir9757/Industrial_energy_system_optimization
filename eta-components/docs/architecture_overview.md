## Architecture overview (Linopy-only)

eta-components is organized around a Linopy-native system orchestrator and a small backend protocol.

### High-level data flow

```mermaid
flowchart LR
  userCode[UserCode]
  basicSystem[BasicSystem]
  components[Units_Networks_Objectives]
  backendProtocol[BackendProtocol]
  linopyBackend[LinopyBackend]
  linopyModel[linopy.Model]
  results[ResultsBundle]

  userCode --> basicSystem
  userCode --> components
  components --> basicSystem
  basicSystem --> backendProtocol
  backendProtocol --> linopyBackend
  linopyBackend --> linopyModel
  linopyModel --> results
  basicSystem --> results
```

### Key modules

- **System orchestration**: `eta_components/milp_component_library/systems.py`
  - `BasicSystem` provides extension points:
    - `add_variable(...)`, `get_var(...)`
    - `add_constraints(name, expr)`
    - `add_objective_term(name, expr, kind=...)`
    - `set_backend_objective(expr, sense=...)`
    - `solve(solver=..., options=...)`
    - `export_results(...)`
- **Backend contract**: `eta_components/milp_component_library/backends/protocol.py`
  - `SolveInfo`, `ResultsBundle`, naming helpers
- **Backend implementation**: `eta_components/milp_component_library/backends/linopy_backend.py`
  - Linopy model storage, solver-option normalization, results export
- **Networks**: `eta_components/milp_component_library/networks.py`
  - Units register power expressions; networks enforce a vectorized balance constraint
- **Objectives**: `eta_components/milp_component_library/objectives.py`
  - Objectives build a backend objective by aggregating registered objective terms

### Extension pattern (recommended)

When implementing new components:

- represent time-structured quantities as `xarray` objects aligned to `system.index`
- avoid Python loops over `(year, period, time)`; prefer vectorized expressions and broadcasting
- do not mutate backend internals directly; use the `BasicSystem` API
