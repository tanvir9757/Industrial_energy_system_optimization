from __future__ import annotations

import xarray as xr

from eta_components.milp_component_library.base_object import BaseObject
from eta_components.milp_component_library.systems import BasicSystem


def test_param_ingestion_scalar_and_dict_and_dim_order() -> None:
    sys = BasicSystem(n_years=1, n_periods=2, n_time_steps=3)
    obj = BaseObject("obj", {}, sys)

    # Scalar expands to all coords.
    da = obj.param(3.2)
    assert da.dims == ("year", "period", "time")
    assert float(da.sel(year=1, period=2, time=3).item()) == 3.2

    # Dict uses (year, period, time) tuple keys; missing keys fall back to default.
    vals = {(1, 1, 1): -5.0, (1, 2, 3): -7.0}
    da2 = obj.param(vals, default=0.0)
    assert float(da2.sel(year=1, period=1, time=1).item()) == -5.0
    assert float(da2.sel(year=1, period=2, time=3).item()) == -7.0
    assert float(da2.sel(year=1, period=1, time=2).item()) == 0.0

    # DataArray is accepted and reordered to canonical dims.
    raw = xr.DataArray(
        [[[1.0], [2.0]], [[3.0], [4.0]], [[5.0], [6.0]]],
        dims=("time", "period", "year"),
        coords={"year": [1], "period": [1, 2], "time": [1, 2, 3]},
        name="raw",
    )
    out = obj.param(raw)
    assert out.dims == ("year", "period", "time")
    assert float(out.sel(year=1, period=2, time=3).item()) == float(raw.sel(year=1, period=2, time=3).item())
