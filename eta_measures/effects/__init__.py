"""Solver-agnostic mathematical effects for transformation measures.

The domain classes in :mod:`eta_measures.model` describe *what* a measure is
and how it is classified. Effects describe *how* a measure changes an
energy-system optimization model in mathematical terms (e.g. demand scaling,
loss reduction, conversion substitution, recovery coupling).

This package intentionally stays independent of any specific MIP library
(Pyomo, PuLP, gurobipy, ...). It provides compact, typed "effect specs" that
can be translated into concrete variables/constraints by an external model
builder.
"""

from eta_measures.effects.base import Effect
from eta_measures.effects.demand_reduction import DemandReduction
from eta_measures.effects.loss_reduction import LossReduction
from eta_measures.effects.efficiency_change import EfficiencyChange
from eta_measures.effects.recovery_potential import RecoveryPotential
from eta_measures.effects.capacity_change import CapacityChange
from eta_measures.effects.commodity_substitution import CommoditySubstitution
from eta_measures.effects.heat_recovery_demand_coupling import HeatRecoveryDemandCoupling

__all__ = [
    "DemandReduction",
    "LossReduction",
    "EfficiencyChange",
    "RecoveryPotential",
    "HeatRecoveryDemandCoupling",
    "Effect",
    "CapacityChange",
    "CommoditySubstitution",
]
