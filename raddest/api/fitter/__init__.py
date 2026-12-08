"""Fitter classes: likelihood-based (ML), grid-or-point-set search (KS /
energy) and energy-gradient regressors for the flow-based (x, y) regression
models.

The package is layered by role: :mod:`.base` holds :class:`RegressorBase` and
the shared records and checks, :mod:`.ml`, :mod:`.search`, and :mod:`.grad` the
three fit strategies, and :mod:`.models` the concrete regressors that bind a
model family to a strategy. Every public class is importable from here.
"""

from raddest.api.fitter.base import (
    CHECK_MODES,
    BootstrapResult,
    ConfidenceSet,
    EnergyFitRecord,
    MLFitRecord,
    RegressorBase,
)
from raddest.api.fitter.grad import RegressorEnergyGrad
from raddest.api.fitter.ml import RegressorML
from raddest.api.fitter.models import (
    LinearKS,
    LinearML,
    LogLinearEnergyGrad,
    LogLinearEnergyPT,
    LogLinearKS,
    LogLinearML,
    LogLinearStudentTML,
    PiecewiseLogLinearML,
    PiecewiseLogLinearStudentTML,
    SaturatedLogLinearML,
)
from raddest.api.fitter.search import RegressorEnergyPT, RegressorKS, RegressorSearch

__all__ = [
    "CHECK_MODES",
    "BootstrapResult",
    "ConfidenceSet",
    "EnergyFitRecord",
    "LinearKS",
    "LinearML",
    "LogLinearEnergyGrad",
    "LogLinearEnergyPT",
    "LogLinearKS",
    "LogLinearML",
    "LogLinearStudentTML",
    "MLFitRecord",
    "PiecewiseLogLinearML",
    "PiecewiseLogLinearStudentTML",
    "RegressorBase",
    "RegressorEnergyGrad",
    "RegressorEnergyPT",
    "RegressorKS",
    "RegressorML",
    "RegressorSearch",
    "SaturatedLogLinearML",
]
