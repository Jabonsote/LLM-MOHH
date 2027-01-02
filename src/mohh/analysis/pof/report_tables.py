"""Build and export the ranked performance tables from indicator results."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from mohh.analysis.pof.indicators import IndicatorResult
from mohh.analysis.pof.io import PofFile
from mohh.analysis.pof.performance_table import (
    IndicatorRun,
    global_rank_summary,
    performance_table,
    render_global_rank_json,
    render_global_rank_markdown,
    write_critical_difference_plot,
)
from mohh.analysis.pof.performance_table import (
    PerformanceTable as PerformanceTable,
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
from mohh.analysis.pof.scenario_reference import rescope_hv


def runs_from_indicator_values(
    pofs: list[PofFile], results: list[IndicatorResult]
) -> list[IndicatorRun]:
    """Build HV/Riesz runs only from POFs carrying explicit metadata.

    Legacy POFs without ``mohh-pof`` metadata are ignored by this builder:
    their population size and MOEA identity cannot be recovered reliably from
    a filename or from the number of surviving points.
    """
    if len(pofs) != len(results):
        raise ValueError(
            f"pofs ({len(pofs)}) and results ({len(results)}) length mismatch"
        )
    grouped: dict[
        tuple[str, int, int, str, str, str],
        dict[str, list[tuple[str, int, float]]],
    ] = defaultdict(lambda: defaultdict(list))
    for pof, result in zip(pofs, results, strict=True):
        metadata = pof.metadata
        if metadata is None:
            continue
        key = (
            metadata.mop,
            metadata.n_obj,
            metadata.population_size,
            metadata.moea,
            metadata.candidate_id,
            metadata.configuration_id,
        )
        order = _run_order(metadata.run_id, len(grouped[key]["HV"]))
        for indicator, value in result.indicator_values.items():
            grouped[key][indicator].append((metadata.run_id, order, float(value)))

    runs: list[IndicatorRun] = []
    for (
        mop,
        m,
        population,
        moea,
        candidate,
        configuration,
    ), indicators in grouped.items():
        for indicator in sorted(indicators):
            values = sorted(indicators[indicator], key=lambda item: (item[1], item[0]))
            runs.append(
                IndicatorRun(
                    mop=mop,
                    m=m,
                    N=population,
                    moea=moea,
                    indicador=indicator,
                    valores=tuple(value for _, _, value in values),
                    candidate_id=candidate,
                    configuration_id=configuration,
                )
            )
    return runs


def _run_order(run_id: str, fallback: int) -> int:
    """Order numeric repetitions naturally and retain input order otherwise."""
    try:
        return int(run_id)
    except ValueError:
        return fallback


def build_performance_tables(
    pofs: list[PofFile],
    results: list[IndicatorResult],
    *,
    scenario_reference: bool = True,
) -> dict[str, PerformanceTable]:
    """Ranked HV and Riesz tables (mean, std, rank, significance) per indicator.

    Only POFs with explicit ``mohh-pof`` metadata participate. Use
    :func:`runs_from_indicator_values` directly for grouped indicator values.

    With ``scenario_reference`` (the default, matching the reference protocol)
    HV is recomputed with ONE reference point per ``(MOP, m, source POF row
    count)`` scenario over the union of its runs before ranking, so HV of
    different runs/MOEAs is
    comparable. ``scenario_reference=False`` ranks the per-file HV values
    exactly as :func:`evaluate_front` returned them.
    """
    if scenario_reference:
        results = rescope_hv(pofs, results)
    runs = runs_from_indicator_values(pofs, results)
    tables = {}
    for indicator in sorted({run.indicador for run in runs}):
        subset = [run for run in runs if run.indicador == indicator]
        if subset:
            tables[indicator] = performance_table(subset, indicator)
    return tables


def _table_paths(root: Path, indicator: str) -> dict[str, Path]:
    """LaTeX, CSV and Markdown destinations of one indicator table."""
    stem = f"{indicator.lower()}-performance"
    return {
        "latex": root / f"{stem}.tex",
        "csv": root / f"{stem}.csv",
        "markdown": root / f"{stem}.md",
    }


def _write_table(
    table: PerformanceTable,
    indicator: str,
    paths: dict[str, Path],
    caption_context: str,
) -> None:
    """Render one indicator table into its three destination files."""
    stem = paths["latex"].stem
    paths["latex"].write_text(
        render_performance_latex(
            table,
            caption=(
                f"{indicator} | {caption_context}" if caption_context else indicator
            ),
            label=f"tab:{stem}",
        )
        + "\n",
        encoding="utf-8",
    )
    paths["csv"].write_text(render_performance_csv(table), encoding="utf-8")
    paths["markdown"].write_text(
        render_performance_markdown(table) + "\n", encoding="utf-8"
    )


def write_performance_tables(
    tables: dict[str, PerformanceTable],
    directory: str | Path,
    *,
    caption_context: str = "",
) -> dict[str, dict[str, Path]]:
    """Write LaTeX, CSV and Markdown of every indicator table under ``directory``.

    Returns ``{indicator: {format: path}}``. HV and Riesz share the same
    rendering as the reference benchmark app.
    """
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    written: dict[str, dict[str, Path]] = {}
    for indicator, table in tables.items():
        paths = _table_paths(root, indicator)
        _write_table(table, indicator, paths, caption_context)
        written[indicator] = paths
    return written


def write_global_rank_reports(
    resultados: list[IndicatorRun],
    directory: str | Path,
    *,
    alpha: float = 0.05,
) -> dict[str, dict[str, Path]]:
    """Write JSON, Markdown and CD-plot reports per indicator and scope."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    written: dict[str, dict[str, Path]] = {}
    scopes = sorted({(item.candidate_id, item.configuration_id) for item in resultados})
    for candidate, configuration in scopes:
        scoped = [
            item
            for item in resultados
            if item.candidate_id == candidate and item.configuration_id == configuration
        ]
        suffix = ""
        if len(scopes) > 1:
            suffix = (
                f"-{_artifact_component(candidate)}"
                f"-{_artifact_component(configuration)}"
            )
        for indicator in sorted({item.indicador for item in scoped}):
            try:
                summary = global_rank_summary(
                    scoped,
                    indicator,
                    alpha=alpha,
                    candidate_id=candidate,
                    configuration_id=configuration,
                )
            except ValueError:
                continue
            stem = f"{indicator.lower()}-global-ranks{suffix}"
            paths = {
                "json": root / f"{stem}.json",
                "markdown": root / f"{stem}.md",
                "plot": root / f"{stem}-cd.png",
            }
            paths["json"].write_text(render_global_rank_json(summary), encoding="utf-8")
            paths["markdown"].write_text(
                render_global_rank_markdown(summary), encoding="utf-8"
            )
            write_critical_difference_plot(summary, paths["plot"])
            written[f"{indicator}:{candidate}:{configuration}"] = paths
    return written


def _artifact_component(value: str) -> str:
    """Return a safe filename component for a candidate/configuration id."""
    safe = "".join(
        character if character.isalnum() or character in "._-" else "-"
        for character in value
    )
    return safe or "default"


__all__ = [
    "build_performance_tables",
    "runs_from_indicator_values",
    "write_performance_tables",
    "write_global_rank_reports",
]
