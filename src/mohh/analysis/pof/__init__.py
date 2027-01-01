"""Independent POF analysis: read .pof files, compute HV and Riesz energy.

Based on:
- https://github.com/CibrianA04/moeas-BenchMarkApp (HV parameters and tables)
- The final-protocol Riesz ``potential_energy`` (``s = m + 1``, ``log(1 + U)``)

Works standalone on any set of .pof files produced by final evaluation. The
Riesz potential used by default is a front-quality indicator; it does not
replace pymoo's Riesz-energy reference directions for MOEA/D, NSGA-III or
RVEA.
"""

from __future__ import annotations

from mohh.analysis.pof.benchmark_raw import (
    DESIGN_PROTOCOL_ID,
    EXPECTED_REPETITIONS,
    PROTOCOL_ID,
    BenchmarkRawMedian,
    BenchmarkRawRecord,
    build_raw_performance_tables,
    evaluate_raw,
    select_raw_medians,
    validate_raw_inputs,
    write_raw_figures,
    write_raw_medians,
    write_raw_references,
    write_raw_report,
    write_raw_values,
)
from mohh.analysis.pof.benchmark_raw import (
    indicator_runs as benchmark_indicator_runs,
)
from mohh.analysis.pof.indicators import (
    HV_MODOS,
    RIESZ_DISTANCES,
    IndicatorResult,
    compute_hv,
    compute_hv_reference,
    compute_riesz_energy,
    evaluate_front,
    evaluate_fronts,
    rescope_hv,
    scenario_key,
    scenario_references,
    shared_hv_reference,
)
from mohh.analysis.pof.io import PofFile, discover_pofs, read_pof, read_pof_directory
from mohh.analysis.pof.performance_table import (
    CATALOGO,
    GlobalRankSummary,
    IndicatorMeta,
    IndicatorRun,
    PerformanceRow,
    PerformanceTable,
    RankComparison,
    average_rank,
    global_rank_summary,
    performance_table,
    render_global_rank_json,
    render_global_rank_markdown,
    significance,
    write_critical_difference_plot,
)
from mohh.analysis.pof.performance_table import (
    render_csv as render_performance_csv,
)
from mohh.analysis.pof.performance_table import (
    render_latex as render_performance_latex,
)
from mohh.analysis.pof.performance_table import (
    render_markdown as render_performance_markdown,
)
from mohh.analysis.pof.report import (
    build_indicator_table,
    build_performance_tables,
    runs_from_indicator_values,
    write_csv,
    write_global_rank_reports,
    write_markdown,
    write_performance_tables,
)
from mohh.analysis.pof.scenarios import (
    DEFAULT_GROUPING,
    GroupingMode,
    RawScenarioKey,
    ScenarioKey,
    raw_scenario_key,
)
from mohh.indicators.riesz import potential_energy, riesz_kernel

__all__ = [
    "CATALOGO",
    "BenchmarkRawMedian",
    "BenchmarkRawRecord",
    "EXPECTED_REPETITIONS",
    "DESIGN_PROTOCOL_ID",
    "DEFAULT_GROUPING",
    "GroupingMode",
    "RawScenarioKey",
    "HV_MODOS",
    "RIESZ_DISTANCES",
    "IndicatorMeta",
    "IndicatorResult",
    "IndicatorRun",
    "GlobalRankSummary",
    "PerformanceRow",
    "PerformanceTable",
    "RankComparison",
    "PofFile",
    "PROTOCOL_ID",
    "ScenarioKey",
    "average_rank",
    "global_rank_summary",
    "render_global_rank_json",
    "render_global_rank_markdown",
    "build_indicator_table",
    "build_raw_performance_tables",
    "build_performance_tables",
    "compute_hv",
    "compute_hv_reference",
    "compute_riesz_energy",
    "discover_pofs",
    "evaluate_front",
    "evaluate_fronts",
    "evaluate_raw",
    "performance_table",
    "potential_energy",
    "rescope_hv",
    "riesz_kernel",
    "runs_from_indicator_values",
    "read_pof",
    "read_pof_directory",
    "render_performance_csv",
    "render_performance_latex",
    "render_performance_markdown",
    "scenario_key",
    "raw_scenario_key",
    "scenario_references",
    "select_raw_medians",
    "shared_hv_reference",
    "significance",
    "write_csv",
    "write_global_rank_reports",
    "write_markdown",
    "write_performance_tables",
    "write_critical_difference_plot",
    "write_raw_medians",
    "write_raw_figures",
    "write_raw_references",
    "write_raw_report",
    "write_raw_values",
    "validate_raw_inputs",
    "benchmark_indicator_runs",
]
