import pytest


def _build_toy_lp(backend):
    # Build a 3-variable toy LP through the backend protocol only.
    dims = ("scalar",)
    coords = {"scalar": [0]}

    x = backend.add_variable("x", dims=dims, coords=coords, lower=0)
    y = backend.add_variable("y", dims=dims, coords=coords, lower=0)
    z = backend.add_variable("z", dims=dims, coords=coords, lower=0)

    # Backend-agnostic scalar access (Pyomo IndexedVar needs explicit indexing).
    x0, y0, z0 = x[0], y[0], z[0]

    backend.add_constraints("c_demand", x0 + y0 + z0 >= 1)
    backend.add_constraints("c_x_ub", x0 <= 1)
    backend.add_constraints("c_y_ub", y0 <= 1)
    backend.add_constraints("c_z_ub", z0 <= 1)

    backend.set_objective(x0 + 2 * y0 + 3 * z0, sense="min")


def _build_toy_lp_batch(backend):
    dims = ("scalar",)
    coords = {"scalar": [0]}
    x, y, z = backend.add_variables_batch(
        [
            {"name": "x", "dims": dims, "coords": coords, "lower": 0},
            {"name": "y", "dims": dims, "coords": coords, "lower": 0},
            {"name": "z", "dims": dims, "coords": coords, "lower": 0},
        ]
    )
    x0, y0, z0 = x[0], y[0], z[0]
    backend.add_constraints_batch(
        [
            ("c_demand", x0 + y0 + z0 >= 1),
            ("c_x_ub", x0 <= 1),
            ("c_y_ub", y0 <= 1),
            ("c_z_ub", z0 <= 1),
        ]
    )
    backend.set_objective(x0 + 2 * y0 + 3 * z0, sense="min")


def test_backend_protocol_contract_linopy():
    """Backend protocol contract: Linopy backend should solve/export stable results."""
    linopy = pytest.importorskip("linopy")
    from eta_components.milp_component_library.backends.linopy_backend import LinopyBackend

    # Prefer HiGHS if present (linopy commonly ships with HiGHS support).
    solver = next((s for s in ("highs", "cplex") if s in linopy.available_solvers), None)
    if solver is None:
        pytest.skip("No supported solver available for Linopy backend contract test (tried: highs, cplex).")

    lin_backend = LinopyBackend()
    _build_toy_lp(lin_backend)
    solve_info_lin = lin_backend.solve(solver=solver, options={"time_limit_s": 30}, tee=False)
    assert solve_info_lin.objective_value is not None
    assert solve_info_lin.objective_value == pytest.approx(1.0)

    bundle_lin = lin_backend.export_results(solve_info=solve_info_lin)
    assert set(bundle_lin.vars.data_vars) >= {"x", "y", "z"}
    assert bundle_lin.vars["x"].dims == ("scalar",)
    assert list(bundle_lin.vars["x"].coords["scalar"].values) == [0]


def test_backend_batch_protocol_matches_sequential():
    """Batch variable/constraint APIs should stay behaviorally equivalent to sequential calls."""
    linopy = pytest.importorskip("linopy")
    from eta_components.milp_component_library.backends.linopy_backend import LinopyBackend

    solver = next((s for s in ("highs", "cplex") if s in linopy.available_solvers), None)
    if solver is None:
        pytest.skip("No supported solver available for Linopy backend batch contract test.")

    seq_backend = LinopyBackend()
    _build_toy_lp(seq_backend)
    seq_info = seq_backend.solve(solver=solver, options={"time_limit_s": 30}, tee=False)

    batch_backend = LinopyBackend()
    _build_toy_lp_batch(batch_backend)
    batch_info = batch_backend.solve(solver=solver, options={"time_limit_s": 30}, tee=False)

    assert seq_info.objective_value is not None
    assert batch_info.objective_value is not None
    assert batch_info.objective_value == pytest.approx(seq_info.objective_value)


def test_linopy_use_solver_api_direct():
    """With use_solver_api=True and a solver that supports direct API (e.g. highs), solve succeeds (in-memory path)."""
    linopy = pytest.importorskip("linopy")
    from linopy.solver_capabilities import SolverFeature, solver_supports

    from eta_components.milp_component_library.backends.linopy_backend import LinopyBackend

    solver = next(
        (s for s in ("highs", "gurobi", "mosek") if solver_supports(s, SolverFeature.DIRECT_API) and s in linopy.available_solvers),
        None,
    )
    if solver is None:
        pytest.skip("No direct-API solver available (highs, gurobi, mosek) for use_solver_api test.")

    backend = LinopyBackend()
    _build_toy_lp(backend)
    solve_info = backend.solve(
        solver=solver,
        options={"time_limit_s": 30, "use_solver_api": True},
        tee=False,
    )
    assert solve_info.objective_value is not None
    assert solve_info.objective_value == pytest.approx(1.0)


def test_linopy_use_solver_api_ignored_for_file_only_solver():
    """With use_solver_api=True and a solver that does not support direct API (e.g. cplex), solve still succeeds (file-based)."""
    linopy = pytest.importorskip("linopy")
    from linopy.solver_capabilities import SolverFeature, solver_supports

    from eta_components.milp_component_library.backends.linopy_backend import LinopyBackend

    # Pick a solver that does NOT support DIRECT_API but is commonly available (cplex or cbc/glpk if present).
    file_only = [s for s in linopy.available_solvers if not solver_supports(s, SolverFeature.DIRECT_API)]
    if not file_only:
        pytest.skip("No file-only solver available to test use_solver_api ignored (e.g. cplex, cbc, glpk).")
    solver = file_only[0]

    backend = LinopyBackend()
    _build_toy_lp(backend)
    solve_info = backend.solve(
        solver=solver,
        options={"time_limit_s": 30, "use_solver_api": True},
        tee=False,
    )
    assert solve_info.objective_value is not None
    assert solve_info.objective_value == pytest.approx(1.0)
