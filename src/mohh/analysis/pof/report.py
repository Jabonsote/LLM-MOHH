"""Build and export indicator tables from POF analysis results."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from mohh.analysis.pof.indicators import IndicatorResult
from mohh.analysis.pof.io import PofFile
from mohh.analysis.pof.ordering import pof_order_key
from mohh.analysis.pof.performance_table import (
    IndicatorRun,
    PerformanceTable,
    performance_table,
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


@dataclass(frozen=True)
class TableRow:
    label: str
    source: str
    hv: float
    riesz_energy: float
    n_points: int
    n_obj: int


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
    runs: list[IndicatorRun] = []
    for pof, result in zip(pofs, results, strict=True):
        metadata = pof.metadata
        if metadata is None:
            continue
        for indicator, value in (("HV", result.hv), ("Riesz", result.riesz_energy)):
            runs.append(
                IndicatorRun(
                    mop=metadata.mop,
                    m=metadata.n_obj,
                    N=metadata.population_size,
                    moea=metadata.moea,
                    indicador=indicator,
                    valores=(value,),
                )
            )
    return runs


def build_performance_tables(
    pofs: list[PofFile], results: list[IndicatorResult]
) -> dict[str, PerformanceTable]:
    """Ranked HV and Riesz tables (mean, std, rank, significance) per indicator.

    Only POFs with explicit ``mohh-pof`` metadata participate. Use
    :func:`runs_from_indicator_values` directly for grouped indicator values.
    """
    runs = runs_from_indicator_values(pofs, results)
    tables = {}
    for indicator in ("HV", "Riesz"):
        subset = [run for run in runs if run.indicador == indicator]
        if subset:
            tables[indicator] = performance_table(subset, indicator)
    return tables


def build_indicator_table(
    pofs: list[PofFile],
    results: list[IndicatorResult],
) -> list[TableRow]:
    """Pair each POF with its indicator result into table rows."""
    if len(pofs) != len(results):
        raise ValueError(
            f"pofs ({len(pofs)}) and results ({len(results)}) length mismatch"
        )
    rows: list[TableRow] = []
    for pof, res in zip(pofs, results, strict=True):
        rows.append(
            TableRow(
                label=pof.label,
                source=str(pof.path),
                hv=res.hv,
                riesz_energy=res.riesz_energy,
                n_points=res.n_points,
                n_obj=res.n_obj,
            )
        )
    return rows


def write_csv(rows: list[TableRow], path: str | Path) -> Path:
    """Write table rows to CSV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "hv", "riesz_energy", "n_points", "n_obj", "source"])
        for r in rows:
            writer.writerow(
                [
                    r.label,
                    f"{r.hv:.6e}",
                    f"{r.riesz_energy:.6e}",
                    r.n_points,
                    r.n_obj,
                    r.source,
                ]
            )
    return p


def write_markdown(rows: list[TableRow], path: str | Path) -> Path:
    """Write table rows to a Markdown file, one section per frame."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = ["| Label | HV | Riesz Energy | Points | Objs |", "|---|---|---|---|---|"]
    for frame, group in _by_frame(rows):
        lines.append(f"\n### Frame `{frame}`\n")
        lines.extend(_markdown_group(group))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _by_frame(rows: list[TableRow]) -> list[tuple[str, list[TableRow]]]:
    groups: dict[str, list[TableRow]] = {}
    for row in rows:
        frame = pof_order_key(Path(row.source)).frame_id
        groups.setdefault(frame, []).append(row)
    return sorted(groups.items())


def _markdown_group(rows: list[TableRow]) -> list[str]:
    return [
        f"| {row.label} | {row.hv:.6e} | {row.riesz_energy:.6e} "
        f"| {row.n_points} | {row.n_obj} |"
        for row in rows
    ]


def write_performance_tables(
    tables: dict[str, PerformanceTable], directory: str | Path
) -> dict[str, dict[str, Path]]:
    """Write LaTeX, CSV and Markdown of every indicator table under ``directory``.

    Returns ``{indicator: {format: path}}``. HV and Riesz share the same
    rendering as the reference benchmark app.
    """
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    written: dict[str, dict[str, Path]] = {}
    for indicator, table in tables.items():
        stem = f"{indicator.lower()}-performance"
        paths = {
            "latex": root / f"{stem}.tex",
            "csv": root / f"{stem}.csv",
            "markdown": root / f"{stem}.md",
        }
        paths["latex"].write_text(
            render_performance_latex(
                table,
                caption=f"{indicator} performance comparison",
                label=f"tab:{stem}",
            )
            + "\n",
            encoding="utf-8",
        )
        paths["csv"].write_text(render_performance_csv(table), encoding="utf-8")
        paths["markdown"].write_text(
            render_performance_markdown(table) + "\n", encoding="utf-8"
        )
        written[indicator] = paths
    return written
