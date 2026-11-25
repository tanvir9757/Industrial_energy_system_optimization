## Solver configuration

`BasicSystem.solve(...)` forwards to the Linopy backend solver call.

### Basic usage

```python
results = sys.solve(
    solver="highs",
    options={"time_limit_s": 30},
    tee=False,
)
```

### Normalized options

The Linopy backend supports a small set of normalized keys:

- `time_limit_s` (float): wall-clock time limit in seconds
- `mip_gap` (float): relative MIP gap (solver-dependent support)
- `threads` (int): number of threads (solver-dependent support)

These are mapped to solver-native options where known:

- **HiGHS**: `time_limit_s` → `time_limit`
- **CPLEX**: `time_limit_s` → `timelimit`, `mip_gap` → `mipgap`, `threads` → `threads`

### Passing solver-native options explicitly

If you need solver-native options, pass them under `solver_options`:

```python
results = sys.solve(
    solver="highs",
    options={
        "time_limit_s": 30,
        "solver_options": {
            # solver-specific options forwarded to linopy.Model.solve(...)
        },
    },
)
```

Notes:

- Passing unknown keys at the top level of `options` is currently accepted but **deprecated** in the backend
  implementation; prefer `options["solver_options"]`.
- `tee=True` enables backend solver output when supported by the solver / Linopy.
