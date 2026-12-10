"""Independent POF analysis: read .pof files, compute HV and Riesz energy.

Based on:
- https://github.com/CibrianA04/moeas-BenchMarkApp (HV parameters)
- https://github.com/jguillermofc (Riesz Energy parameters)

Works standalone on any set of .pof files produced by final evaluation.
"""

from __future__ import annotations

from mohh.analysis.pof.indicators import (
    HV_MODOS,
    RIESZ_DISTANCES,
    IndicatorResult,
    compute_hv,
    compute_hv_reference,
    compute_riesz_energy,
    evaluate_front,
)
from mohh.analysis.pof.io import PofFile, discover_pofs, read_pof, read_pof_directory
from mohh.analysis.pof.report import build_indicator_table, write_csv, write_markdown

__all__ = [
    "HV_MODOS",
    "RIESZ_DISTANCES",
    "IndicatorResult",
    "PofFile",
    "build_indicator_table",
    "compute_hv",
    "compute_hv_reference",
    "compute_riesz_energy",
    "discover_pofs",
    "evaluate_front",
    "read_pof",
    "read_pof_directory",
    "write_csv",
    "write_markdown",
]
