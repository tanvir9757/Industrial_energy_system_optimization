from __future__ import annotations

from types import SimpleNamespace

import eta_components.milp_component_library as mcl
from compat.eta_incerto.variants.simple_electrical_dispatch import DispatchGenerator


def test_components_expose_model_shim_namespace() -> None:
    sys = mcl.systems.BasicSystem(n_years=1, n_periods=1, n_time_steps=1)
    el = mcl.networks.Electrical("el", {}, sys)

    sink = mcl.sources_sinks.SimpleElectricitySink("demand", {"P_in": {(1, 1, 1): -1.0}}, sys, electrical_network=el)
    gen = DispatchGenerator("gen", {"marginal_cost": 1.0}, sys, electrical_network=el)

    # Network + units derive from BaseObject and must carry the legacy `.model` shim.
    for obj in (el, sink, gen):
        assert hasattr(obj, "model")
        assert isinstance(obj.model, SimpleNamespace)
        obj.model.compat_marker = "ok"
        assert obj.model.compat_marker == "ok"
