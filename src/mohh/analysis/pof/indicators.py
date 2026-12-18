"""Quality indicators for Pareto fronts: Hypervolume and final Riesz energy.

HV parameters from https://github.com/CibrianA04/moeas-BenchMarkApp
The final Riesz indicator is the reference ``potential_energy`` of a ``.pof``
front (``s = m + 1``, ``log(1 + U)``) after the caller supplies unit-box
coordinates. :mod:`mohh.indicators.riesz` itself does not normalize. It is
distinct from pymoo's Riesz-energy
reference-direction factory used by MOEA/D, NSGA-III and RVEA.

The implementations live in :mod:`mohh.analysis.pof.hypervolume` (HV and its
reference modes), :mod:`mohh.analysis.pof.riesz_indicators` (s-energy and
unit-box scaling), :mod:`mohh.analysis.pof.scenario_reference` (one reference
per ``(MOP, m, N)`` scenario) and :mod:`mohh.analysis.pof.front_evaluation`
(per-file results); this module re-exports them so existing imports keep
working.
"""

from __future__ import annotations

from mohh.analysis.pof.front_evaluation import (  # noqa: F401 - re-exported
    IndicatorResult,
    evaluate_front,
    evaluate_fronts,
)
from mohh.analysis.pof.hypervolume import (  # noqa: F401 - re-exported
    HV_MODOS,
    compute_hv,
    compute_hv_reference,
)
from mohh.analysis.pof.riesz_indicators import (  # noqa: F401 - re-exported
    RIESZ_DISTANCES,
    compute_riesz_energy,
    normalize_by_bounds,
)
from mohh.analysis.pof.scenario_reference import (  # noqa: F401 - re-exported
    rescope_hv,
    scenario_references,
    shared_hv_reference,
)
from mohh.analysis.pof.scenarios import ScenarioKey, scenario_key  # noqa: F401

__all__ = [
    "HV_MODOS",
    "RIESZ_DISTANCES",
    "IndicatorResult",
    "ScenarioKey",
    "compute_hv",
    "compute_hv_reference",
    "compute_riesz_energy",
    "evaluate_front",
    "evaluate_fronts",
    "normalize_by_bounds",
    "rescope_hv",
    "scenario_key",
    "scenario_references",
    "shared_hv_reference",
]
