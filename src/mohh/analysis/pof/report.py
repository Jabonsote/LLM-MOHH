"""Build and export indicator tables from POF analysis results."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from mohh.analysis.pof.indicators import IndicatorResult
from mohh.analysis.pof.io import PofFile
from mohh.analysis.pof.ordering import pof_order_key
from mohh.analysis.pof.report_tables import (  # noqa: F401 - re-exported
    build_performance_tables,
    runs_from_indicator_values,
    write_global_rank_reports,
    write_performance_tables,
)
from mohh.analysis.pof.scenario_reference import rescope_hv


@dataclass(frozen=True)
class TableRow:
    label: str
    source: str
    hv: float
    riesz_energy: float
    n_points: int
    n_obj: int


def build_indicator_table(
    pofs: list[PofFile],
    results: list[IndicatorResult],
    *,
    scenario_reference: bool = True,
) -> list[TableRow]:
    """Pair each POF with its indicator result into table rows.

    Like :func:`build_performance_tables`, HV uses one reference point per
    ``(MOP, m, N)`` scenario by default (the reference protocol); pass
    ``scenario_reference=False`` to keep the per-file values untouched.
    """
    if scenario_reference:
        results = rescope_hv(pofs, results)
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


__all__ = [
    "TableRow",
    "build_indicator_table",
    "build_performance_tables",
    "runs_from_indicator_values",
    "write_csv",
    "write_global_rank_reports",
    "write_markdown",
    "write_performance_tables",
]
