## Indexing and parameters

eta-components uses `xarray` for labelled, vectorized quantities.

### Canonical dimensions

The deterministic time-structure dimensions are:

- `year`
- `period`
- `time`

The canonical *overall* dim precedence is defined in
[`eta_components/milp_component_library/indexing.py`](../eta_components/milp_component_library/indexing.py) as:

- `("scenario", "year", "period", "time")` (with `scenario` optional)

`BasicSystem` exposes the coordinate container as:

- `system.index` (an `xarray.Dataset` of coords)

### Creating aligned parameters (`BaseObject.param`)

Most units/networks/objectives derive from `BaseObject`, which provides:

- `param(value, dims=("year","period","time"), coords=None, default=0, name=None) -> xarray.DataArray`

Supported input shapes:

- scalar: `3.2`
- dict mapping index tuples to values: `{(1,1,1): 5.0, (1,1,2): 6.0, ...}`
- `xarray.DataArray`: will be reordered to the canonical dimension order

Example: fixed electricity demand on `(year, period, time)`:

```python
demand = {(1, 1, 1): -5.0, (1, 1, 2): -4.0}
sink = mcl.sources_sinks.SimpleElectricitySink("demand", {"P_in": demand}, sys, electrical_network=el)
```

### Stable dim ordering

Use `ensure_dim_order(da)` to reorder a `DataArray` to the canonical dim order. This helps avoid subtle broadcasting or
alignment issues when combining expressions.

### Stacking/unstacking time

For some workflows (export, vectorization, reshaping), it can be useful to stack time dims:

- `stack_time(da)`: stacks `(year, period, time)` into `time_index`
- `unstack_time(da)`: reverses that operation

Both helpers live in [`eta_components/milp_component_library/indexing.py`](../eta_components/milp_component_library/indexing.py).
