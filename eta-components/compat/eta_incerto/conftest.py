from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def solver_name() -> str:
    """Return an available LP/MILP solver name for Linopy or skip.

    The compatibility suite prefers HiGHS (most common), with optional fallback to CPLEX if present.
    """

    linopy = pytest.importorskip("linopy")
    for cand in ("highs", "cplex"):
        if cand in getattr(linopy, "available_solvers", ()):
            return cand
    pytest.skip("No supported solver available for Linopy compatibility tests (tried: highs, cplex).")
