from __future__ import annotations

import math

import pytest
import xarray as xr

from compat.eta_incerto.variants.simple_heating_dispatch import build_system
from eta_components.milp_component_library.backends.protocol import ResultsBundle


def test_variant_simple_heating_dispatch_contract(solver_name: str) -> None:
    sys = build_system()
    bundle = sys.solve(solver=solver_name, options={"time_limit_s": 30})

    assert isinstance(bundle, ResultsBundle)
    assert bundle.solve_info.solver == solver_name
    assert bundle.solve_info.objective_value is not None
    assert math.isfinite(float(bundle.solve_info.objective_value))

    assert isinstance(bundle.vars, xr.Dataset)
    assert isinstance(bundle.derived, xr.Dataset)

    assert "boiler_like__p" in bundle.vars
    p = bundle.vars["boiler_like__p"]
    assert p.dims == ("year", "period", "time")
    assert list(p.coords["year"].values) == [1]
    assert list(p.coords["period"].values) == [1, 2]
    assert list(p.coords["time"].values) == list(range(1, 25))

    # Heat demand is negative; generator must match as positive production.
    assert p.sel(year=1, period=1, time=1).item() == pytest.approx(10.0)
    assert p.sel(year=1, period=1, time=24).item() == pytest.approx(10.0)
    assert p.sel(year=1, period=2, time=1).item() == pytest.approx(12.0)
    assert p.sel(year=1, period=2, time=24).item() == pytest.approx(12.0)
