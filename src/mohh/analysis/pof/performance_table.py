"""Statistical performance tables ported from moeas-BenchMarkApp.

Faithful Python port of ``CreateIndicator/createIndicatorTable.R`` as already
translated in ``fast/moeas-BenchMarkApp/domain/{statistics,tables}.py``, kept
dependency-light: plain dataclasses and lists instead of pandas.

Pipeline:
- ``indicator_runs``: one record per (MOP, m, N, MOEA, indicator) with the
  indicator value of every run.
- ``summarize`` / ``rank_runs`` / ``significance``: the per-cell statistics.
- ``performance_table``: structured rows (MOP, m, N) x MOEA -> mean, std, rank,
  significant.
- ``render_latex`` / ``render_csv`` / ``render_markdown``: the exact renderings
  of the reference table (gray cells for rank 1/2, ``\\#`` when the winner beats
  a cell with p <= alpha, ``N/A`` when a cell has no data).

The R script remains the validation oracle: ranking ties break by the order in
which MOEAs appear, mirroring R's stable ``order()`` over its fixed vector.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from statistics import mean, stdev
from typing import Literal, Sequence

Sense = Literal["max", "min"]
ALPHA = 0.05


@dataclass(frozen=True)
class IndicatorMeta:
    """One indicator of the reference catalog."""

    id: str
    nombre: str
    sentido: Sense
    requiere_ref: bool
    compliance: str
    grupo: str
    descripcion: str = ""


#: Catalog of the reference app (same ids, directions and compliance classes).
CATALOGO: dict[str, IndicatorMeta] = {
    meta.id: meta
    for meta in (
        IndicatorMeta(
            "HV",
            "HV (Hypervolume)",
            "max",
            False,
            "strict",
            "principal",
            "Volumen dominado respecto a un punto de referencia.",
        ),
        IndicatorMeta(
            "IGD",
            "IGD",
            "min",
            True,
            "no",
            "principal",
            "Distancia media del frente de referencia al PFA.",
        ),
        IndicatorMeta(
            "IGD+", "IGD+", "min", True, "weak", "principal", "Variante de IGD."
        ),
        IndicatorMeta("R2", "R2", "min", True, "weak", "principal", ""),
        IndicatorMeta(
            "Dp",
            "Delta p",
            "min",
            True,
            "no",
            "principal",
            "Distancia de Hausdorff promediada (combina GD e IGD).",
        ),
        IndicatorMeta(
            "Eps+",
            "Epsilon+ (aditivo)",
            "min",
            True,
            "weak",
            "principal",
            "Minimo desplazamiento aditivo para dominar la referencia.",
        ),
        IndicatorMeta(
            "Riesz",
            "Riesz s-energy",
            "min",
            False,
            "no",
            "secundario",
            "Energia de pares: mide uniformidad de la distribucion.",
        ),
        IndicatorMeta(
            "SPD",
            "Solow-Polasky (SPD)",
            "max",
            False,
            "no",
            "secundario",
            "Diversidad del conjunto de soluciones.",
        ),
    )
}


@dataclass(frozen=True)
class IndicatorRun:
    """One (MOP, m, N, MOEA, indicator) cell with its per-run values."""

    mop: str
    m: int
    N: int
    moea: str
    indicador: str
    valores: tuple[float, ...]


@dataclass(frozen=True)
class CellStats:
    """Mean, std, rank and significance marks of one MOEA in one row."""

    media: float
    desv: float
    rank: int
    sig: bool


@dataclass(frozen=True)
class PerformanceRow:
    """One (MOP, m, N) row with one cell per MOEA (None = no data)."""

    mop: str
    m: int
    N: int
    cells: dict[str, CellStats | None]


@dataclass(frozen=True)
class PerformanceTable:
    """Structured table of one indicator."""

    indicador: str
    sentido: Sense
    moeas: tuple[str, ...]
    rows: tuple[PerformanceRow, ...]


def indicator_runs(
    resultados: Sequence[IndicatorRun], ind_id: str
) -> list[IndicatorRun]:
    """Filter the per-run records of one indicator."""
    if ind_id not in CATALOGO:
        raise KeyError(f"Indicador desconocido: '{ind_id}'.")
    return [item for item in resultados if item.indicador == ind_id]


def aggregate(valores: Sequence[float]) -> tuple[float, float]:
    """Return (mean, sample std with ddof=1 like R's sd())."""
    values = [float(value) for value in valores]
    if not values:
        return math.nan, math.nan
    deviation = stdev(values) if len(values) > 1 else 0.0
    return mean(values), float(deviation)


def rank_runs(
    resultados: Sequence[IndicatorRun],
) -> list[tuple[str, int, int, str, str, float, int]]:
    """Rank MOEAs per (MOP, m, N) by mean, 1 = best, stable ties like R.

    Returns tuples ``(mop, m, N, indicador, moea, media, rank)``.
    """
    groups: dict[tuple[str, int, int, str], list[tuple[str, float]]] = {}
    for item in resultados:
        key = (item.mop, item.m, item.N, item.indicador)
        groups.setdefault(key, []).append((item.moea, float(mean(item.valores))))
    rows = []
    for (mop, m, n_pob, indicador), items in groups.items():
        sentido = CATALOGO[indicador].sentido
        ordered = sorted(items, key=lambda pair: pair[1], reverse=(sentido == "max"))
        for position, (moea, media) in enumerate(ordered, start=1):
            rows.append((mop, m, n_pob, indicador, moea, media, position))
    return rows


def significance(
    resultados: Sequence[IndicatorRun], alpha: float = ALPHA
) -> list[dict[str, object]]:
    """Mann-Whitney U of the winner against every rival, one-sided, p <= alpha.

    Runs are independent samples (not paired), the alternative points towards
    the winner and there is no multiple-test correction, exactly like the R
    script. Groups with fewer than two MOEAs are skipped.
    """
    from scipy.stats import mannwhitneyu  # type: ignore[import-untyped]

    groups: dict[tuple[str, int, int, str], dict[str, list[float]]] = {}
    for item in resultados:
        key = (item.mop, item.m, item.N, item.indicador)
        groups.setdefault(key, {}).setdefault(item.moea, []).extend(item.valores)
    rows: list[dict[str, object]] = []
    for (mop, m, n_pob, indicador), por_moea in groups.items():
        if len(por_moea) < 2:
            continue
        sentido = CATALOGO[indicador].sentido
        medias: dict[str, float] = {
            moea: float(mean(values)) for moea, values in por_moea.items()
        }
        if sentido == "max":
            ganador, alternativa = max(medias, key=lambda name: medias[name]), "greater"
        else:
            ganador, alternativa = min(medias, key=lambda name: medias[name]), "less"
        for rival, values in por_moea.items():
            if rival == ganador:
                continue
            try:
                p = float(
                    mannwhitneyu(
                        por_moea[ganador], values, alternative=alternativa
                    ).pvalue
                )
            except ValueError:
                p = math.nan
            rows.append(
                {
                    "mop": mop,
                    "m": m,
                    "N": n_pob,
                    "indicador": indicador,
                    "sentido": sentido,
                    "ganador": ganador,
                    "media_ganador": medias[ganador],
                    "rival": rival,
                    "media_rival": medias[rival],
                    "p_value": p,
                    "alternativa": alternativa,
                    "significativo": bool(p <= alpha),
                }
            )
    return rows


def performance_table(
    resultados: Sequence[IndicatorRun], ind_id: str
) -> PerformanceTable:
    """Build the structured table of one indicator (the R table's content)."""
    subset = indicator_runs(resultados, ind_id)
    if not subset:
        raise ValueError(f"no runs recorded for indicator '{ind_id}'")
    sentido = CATALOGO[ind_id].sentido
    moeas = tuple(dict.fromkeys(item.moea for item in subset))
    deviations = {
        (item.mop, item.m, item.N, item.moea): aggregate(item.valores)[1]
        for item in subset
    }
    stats: dict[tuple[str, int, int, str], CellStats] = {}
    for mop, m, n_pob, _, moea, media, rank in rank_runs(subset):
        stats[(mop, m, n_pob, moea)] = CellStats(
            media=media, desv=deviations[(mop, m, n_pob, moea)], rank=rank, sig=False
        )
    significant_pairs = {
        (row["mop"], row["m"], row["N"], row["rival"])
        for row in significance(subset)
        if row["significativo"]
    }
    combos = sorted({(item.mop, item.m, item.N) for item in subset})
    rows = []
    for mop, m, n_pob in combos:
        cells: dict[str, CellStats | None] = {}
        for moea in moeas:
            cell = stats.get((mop, m, n_pob, moea))
            if cell is None:
                cells[moea] = None
            else:
                cells[moea] = CellStats(
                    media=cell.media,
                    desv=cell.desv,
                    rank=cell.rank,
                    sig=(mop, m, n_pob, moea) in significant_pairs,
                )
        rows.append(PerformanceRow(mop, m, n_pob, cells))
    return PerformanceTable(ind_id, sentido, moeas, tuple(rows))


def _esc(texto: str) -> str:
    """Escape LaTeX special characters in names (e.g. Two_Arch2)."""
    return re.sub(r"([&%#_])", r"\\\1", str(texto))


def _cell_latex(cell: CellStats | None) -> str:
    if cell is None:
        return " & N/A"
    mark = "\\#" if (cell.rank != 1 and cell.sig) else ""
    body = (
        f"\\specialcell{{{cell.media:.3e}$^{{{cell.rank}}}${mark} "
        f"\\\\ ({cell.desv:.3e})}}"
    )
    if cell.rank == 1:
        return " & \\cellcolor[gray]{0.5} " + body
    if cell.rank == 2:
        return " & \\cellcolor[gray]{0.8} " + body
    return " & " + body


def render_latex(table: PerformanceTable, caption: str, label: str) -> str:
    """Render the table exactly like the R script (gray ranks, ``\\#``, N/A).

    Requires ``\\usepackage{multirow}``, ``\\usepackage{colortbl}`` and the
    ``\\specialcell`` definition used by the reference document.
    """
    ncols = 3 + len(table.moeas)
    lines = [
        f"% Tabla de desempeno: {CATALOGO[table.indicador].nombre} "
        f"(sentido: {table.sentido})",
        "\\begin{table}",
        "\\begin{tabular}{|c|c|c|" + "c|" * len(table.moeas) + "}",
        "\\hline",
        "{\\bf MOP} & {\\bf m} & {\\bf N}"
        + "".join(" & {\\bf " + _esc(moea) + "}" for moea in table.moeas)
        + " \\\\",
        "\\hline",
    ]
    blocks: list[tuple[tuple[str, int], list[PerformanceRow]]] = []
    for row in table.rows:
        key = (row.mop, row.m)
        if blocks and blocks[-1][0] == key:
            blocks[-1][1].append(row)
        else:
            blocks.append((key, [row]))
    for (mop, m), rows in blocks:
        size = len(rows)
        for index, row in enumerate(rows):
            if index == 0:
                prefix = (
                    f"\\multirow{{{size}}}{{*}}{{{_esc(mop)}}}"
                    f" & \\multirow{{{size}}}{{*}}{{{m}}} & {row.N}"
                )
            else:
                prefix = f"& & {row.N}"
            cells = "".join(_cell_latex(row.cells.get(moea)) for moea in table.moeas)
            lines.append(f"{prefix}{cells} \\\\ \\cline{{3-{ncols}}}")
        lines.append("\\hline")
        lines.append("\\hline")
    lines += [
        "\\hline",
        "\\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def render_csv(table: PerformanceTable) -> str:
    """Long/tidy CSV: one row per (MOP, m, N, MOEA) cell."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["MOP", "m", "N", "MOEA", "media", "desv", "rank", "sig"])
    for row in table.rows:
        for moea in table.moeas:
            cell = row.cells.get(moea)
            if cell is None:
                writer.writerow([row.mop, row.m, row.N, moea, "", "", "", ""])
            else:
                writer.writerow(
                    [
                        row.mop,
                        row.m,
                        row.N,
                        moea,
                        f"{cell.media:.6e}",
                        f"{cell.desv:.6e}",
                        cell.rank,
                        cell.sig,
                    ]
                )
    return buffer.getvalue()


def render_markdown(table: PerformanceTable) -> str:
    """Markdown table with the best mean of each row in bold."""
    columns = ["MOP", "m", "N", *table.moeas]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in table.rows:
        values = [row.mop, str(row.m), str(row.N)]
        for moea in table.moeas:
            cell = row.cells.get(moea)
            if cell is None:
                values.append("N/A")
            else:
                text = f"{cell.media:.3e} ({cell.desv:.3e})"
                values.append(f"**{text}**" if cell.rank == 1 else text)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def average_rank(table: PerformanceTable) -> dict[str, float]:
    """Mean rank per MOEA (the ``*_avgRank.txt`` of the R script)."""
    ranks: dict[str, list[int]] = {moea: [] for moea in table.moeas}
    for row in table.rows:
        for moea, cell in row.cells.items():
            if cell is not None:
                ranks[moea].append(cell.rank)
    return {moea: float(mean(values)) for moea, values in ranks.items() if values}
