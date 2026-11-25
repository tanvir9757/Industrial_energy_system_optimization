import pytest


def test_basic_system_linopy_smoke():
    """Integration smoke: build a toy LP via BasicSystem extension points and solve with Linopy backend."""
    linopy = pytest.importorskip("linopy")

    from eta_components.milp_component_library.systems import BasicSystem

    if "highs" not in linopy.available_solvers:
        pytest.skip("HiGHS solver not available for Linopy smoke test.")

    sys = BasicSystem(n_years=1, n_periods=1, n_time_steps=1, backend="linopy")

    dims = ("scalar",)
    coords = {"scalar": [0]}

    x = sys.add_variable("x", dims=dims, coords=coords, lower=0)
    y = sys.add_variable("y", dims=dims, coords=coords, lower=0)
    z = sys.add_variable("z", dims=dims, coords=coords, lower=0)

    x0, y0, z0 = x[0], y[0], z[0]
    sys.add_constraints("c_demand", x0 + y0 + z0 >= 1)
    sys.add_constraints("c_x_ub", x0 <= 1)
    sys.add_constraints("c_y_ub", y0 <= 1)
    sys.add_constraints("c_z_ub", z0 <= 1)

    sys.set_backend_objective(x0 + 2 * y0 + 3 * z0, sense="min")
    bundle = sys.solve(solver="highs", options={"time_limit_s": 30}, tee=False)

    assert bundle.solve_info.objective_value == pytest.approx(1.0)
    assert set(bundle.vars.data_vars) >= {"x", "y", "z"}
    assert bundle.vars["x"].dims == ("scalar",)
    assert list(bundle.vars["x"].coords["scalar"].values) == [0]


def test_system_linopy_solve_with_use_solver_api():
    """BasicSystem.solve with use_solver_api=True uses in-memory path when solver supports it."""
    linopy = pytest.importorskip("linopy")

    from eta_components.milp_component_library.systems import BasicSystem

    if "highs" not in linopy.available_solvers:
        pytest.skip("HiGHS solver not available for use_solver_api smoke test.")

    sys = BasicSystem(n_years=1, n_periods=1, n_time_steps=1, backend="linopy")
    dims = ("scalar",)
    coords = {"scalar": [0]}
    x = sys.add_variable("x", dims=dims, coords=coords, lower=0)
    y = sys.add_variable("y", dims=dims, coords=coords, lower=0)
    z = sys.add_variable("z", dims=dims, coords=coords, lower=0)
    x0, y0, z0 = x[0], y[0], z[0]
    sys.add_constraints("c_demand", x0 + y0 + z0 >= 1)
    sys.add_constraints("c_x_ub", x0 <= 1)
    sys.add_constraints("c_y_ub", y0 <= 1)
    sys.add_constraints("c_z_ub", z0 <= 1)
    sys.set_backend_objective(x0 + 2 * y0 + 3 * z0, sense="min")

    bundle = sys.solve(
        solver="highs",
        options={"time_limit_s": 30, "use_solver_api": True},
        tee=False,
    )
    assert bundle.solve_info.objective_value == pytest.approx(1.0)
    assert set(bundle.vars.data_vars) >= {"x", "y", "z"}
