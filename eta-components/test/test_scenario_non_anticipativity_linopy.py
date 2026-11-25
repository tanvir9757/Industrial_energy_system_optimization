import pytest


def test_non_anticipativity_smoke_linopy():
    """Smoke: scenario dim + non-anticipativity constraints enforce equality across scenarios."""
    linopy = pytest.importorskip("linopy")

    if "highs" not in linopy.available_solvers:
        pytest.skip("HiGHS solver not available for Linopy scenario smoke test.")

    from eta_components.milp_component_library.systems import BasicSystem

    sys = BasicSystem(n_years=1, n_periods=1, n_time_steps=1, n_scenarios=2, backend="linopy")

    dims = ("scenario", "year", "period", "time")
    coords = {"scenario": [1, 2], "year": [1], "period": [1], "time": [1]}

    x = sys.add_variable("x", dims=dims, coords=coords, lower=0)

    # Scenario-specific minimum requirements.
    sys.add_constraints("req_s1", x.sel(scenario=1) >= 1)
    sys.add_constraints("req_s2", x.sel(scenario=2) >= 2)

    # Enforce equality across scenarios for the whole stage (only one time step here).
    sys.add_non_anticipativity(x, {"time_max": 1}, name="na_x", anchor="scenario0")

    # Minimize total x (sum across all dims).
    sys.set_backend_objective(x.sum(), sense="min")
    res = sys.solve(solver="highs", options={"time_limit_s": 30})

    assert res.vars["x"].sel(scenario=1, year=1, period=1, time=1).item() == pytest.approx(2.0)
    assert res.vars["x"].sel(scenario=2, year=1, period=1, time=1).item() == pytest.approx(2.0)
