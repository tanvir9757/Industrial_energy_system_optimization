import pytest


class _DummyUnit:
    def __init__(self, name: str):
        self.name = name


def test_linopy_network_power_balance_enforced():
    """Network migration smoke: _BaseNetwork power balance builds a Linopy vectorized constraint."""
    linopy = pytest.importorskip("linopy")

    if "highs" not in linopy.available_solvers:
        pytest.skip("HiGHS solver not available for Linopy network smoke test.")

    from eta_components.milp_component_library.networks import Electrical, PowerSign
    from eta_components.milp_component_library.systems import BasicSystem

    sys = BasicSystem(n_years=1, n_periods=1, n_time_steps=1, backend="linopy")
    net = Electrical("el_net", {}, sys)

    coords = {"year": [1], "period": [1], "time": [1]}
    dims = ("year", "period", "time")

    # Producer >= 0, Consumer <= 0
    p_prod = sys.add_variable("p_prod", dims=dims, coords=coords, lower=0, upper=1)
    p_cons = sys.add_variable("p_cons", dims=dims, coords=coords, lower=-1, upper=0)

    u_prod = _DummyUnit("producer")
    u_cons = _DummyUnit("consumer")
    net.register_unit(u_prod, p_prod, PowerSign.POSITIVE)
    net.register_unit(u_cons, p_cons, PowerSign.NEGATIVE)

    # Fix producer to 1. Then balance enforces consumer = -1.
    sys.add_constraints("fix_prod", p_prod == 1)
    sys.set_backend_objective(0 * p_prod, sense="min")

    res = sys.solve(solver="highs", options={"time_limit_s": 30})
    assert res.solve_info.status is not None

    assert res.vars["p_prod"].sel(year=1, period=1, time=1).item() == pytest.approx(1.0)
    assert res.vars["p_cons"].sel(year=1, period=1, time=1).item() == pytest.approx(-1.0)
