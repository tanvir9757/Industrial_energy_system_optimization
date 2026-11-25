from __future__ import annotations

import math

import pytest
import xarray as xr

from compat.eta_incerto.variants.simple_electrical_dispatch import build_system
from eta_components.milp_component_library.backends.protocol import ResultsBundle


def test_variant_simple_electrical_dispatch_contract(solver_name: str) -> None:
    sys = build_system()
    bundle = sys.solve(solver=solver_name, options={"time_limit_s": 30})

    assert isinstance(bundle, ResultsBundle)
    assert bundle.solve_info.solver == solver_name
    assert bundle.solve_info.objective_value is not None
    assert math.isfinite(float(bundle.solve_info.objective_value))

    assert isinstance(bundle.vars, xr.Dataset)
    assert isinstance(bundle.derived, xr.Dataset)

    assert "gen__p" in bundle.vars
    p = bundle.vars["gen__p"]
    assert p.dims == ("year", "period", "time")
    assert list(p.coords["year"].values) == [1]
    assert list(p.coords["period"].values) == [1, 2]
    assert list(p.coords["time"].values) == [1, 2, 3]

    # Demand is negative; generator must match it as positive production.
    expected = {
        (1, 1, 1): 5.0,
        (1, 1, 2): 4.0,
        (1, 1, 3): 6.0,
        (1, 2, 1): 3.0,
        (1, 2, 2): 2.0,
        (1, 2, 3): 5.0,
    }
    for (y, per, t), val in expected.items():
        assert p.sel(year=y, period=per, time=t).item() == pytest.approx(val)
