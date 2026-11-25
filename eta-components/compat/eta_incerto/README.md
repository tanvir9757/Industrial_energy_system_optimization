## eta-incerto compatibility tests (portable)

This folder contains a **portable pytest suite** that is intended to be **copied/vendored into the eta-incerto repo**
and executed in **eta-incerto CI** to ensure `eta-components` upgrades do not break the integration contract.

### What this suite asserts (contract-level only)

- `BasicSystem.solve(...)` returns a stable `ResultsBundle` schema (`solve_info`, `vars`, `derived`)
- `vars` is an `xarray.Dataset` with predictable dims/coords for constructed variables
- `BaseObject.param(...)` accepts scalars, `(year,period,time)` dicts, and `xarray.DataArray` and preserves dim order
- scenario/non-anticipativity semantics remain stable
- legacy `.model` shim exists (namespace-like) on components

### What this suite intentionally does NOT assert

- internal Linopy model structure
- performance characteristics
- large-scale factory models

### Requirements (recommended)

- Python 3.11+
- `eta-components` installed (from PyPI or editable)
- Linopy + solver:
  - recommended: HiGHS via `highspy`

If Linopy or a supported solver is not available, solver-dependent tests will **skip**.

### Running

From the eta-incerto repo root (after vendoring this folder):

```bash
pytest compat/eta_incerto -q
```

### Updating the contract

If you need to change the integration boundary:

- update the contract in `cross-repo.md` (eta-incerto repo) and in eta-components code
- update these tests (they are the enforcement mechanism in eta-incerto CI)
