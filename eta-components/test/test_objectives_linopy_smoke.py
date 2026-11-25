import pytest


def test_static_cost_linopy_smoke():
    """Smoke: StaticCost can build a backend objective from objective terms on Linopy backend."""
    linopy = pytest.importorskip("linopy")

    if "highs" not in linopy.available_solvers:
        pytest.skip("HiGHS solver not available for Linopy objective smoke test.")

    from eta_components.milp_component_library.objectives import StaticCost
    from eta_components.milp_component_library.systems import BasicSystem

    sys = BasicSystem(n_years=1, n_periods=1, n_time_steps=1, backend="linopy")

    dims = ("year", "period", "time")
    coords = {"year": [1], "period": [1], "time": [1]}
    x = sys.add_variable("x", dims=dims, coords=coords, lower=0, upper=10)

    # Enforce x == 2.
    sys.add_constraints("fix_x", x == 2)

    # Register opex cost term: 5 * x (already time-structured).
    sys.add_objective_term("opex_x", 5 * x, kind="opex")

    obj = StaticCost("obj", {"weights": {(1, 1): 1.0}, "sense": "minimize"}, sys)
    sys.set_objective(obj)
    res = sys.solve(solver="highs", options={"time_limit_s": 30})

    assert res.solve_info.objective_value == pytest.approx(10.0)


def test_emissions_objective_linopy_smoke():
    """Smoke: Emissions objective can build a backend objective from emissions terms on Linopy backend."""
    linopy = pytest.importorskip("linopy")

    if "highs" not in linopy.available_solvers:
        pytest.skip("HiGHS solver not available for Linopy objective smoke test.")

    from eta_components.milp_component_library.objectives import Emissions
    from eta_components.milp_component_library.systems import BasicSystem

    sys = BasicSystem(n_years=1, n_periods=1, n_time_steps=1, backend="linopy")

    dims = ("year", "period", "time")
    coords = {"year": [1], "period": [1], "time": [1]}
    e = sys.add_variable("e", dims=dims, coords=coords, lower=0, upper=10)
    sys.add_constraints("fix_e", e == 3)

    sys.add_objective_term("emissions_e", e, kind="emissions")

    obj = Emissions("obj", {"weights": {(1, 1): 1.0}, "sense": "minimize"}, sys)
    sys.set_objective(obj)
    res = sys.solve(solver="highs", options={"time_limit_s": 30})

    assert res.solve_info.objective_value == pytest.approx(3.0)
