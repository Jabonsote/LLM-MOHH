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
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Literal, Sequence

Sense = Literal["max", "min"]
ALPHA = 0.05
MIN_GLOBAL_SCENARIOS = 2
MIN_FRIEDMAN_TREATMENTS = 3
NEMENYI_VARIANCE_FACTOR = 6.0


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
    candidate_id: str = ""
    configuration_id: str = "default"


@dataclass(frozen=True)
class CellStats:
    """Mean, std, rank and significance marks of one MOEA in one row."""

    media: float
    desv: float
    n: int
    rank: int
    sig: bool


@dataclass(frozen=True)
class PerformanceRow:
    """One (MOP, m, N) row with one cell per MOEA (None = no data)."""

    mop: str
    m: int
    N: int
    cells: dict[str, CellStats | None]
    candidate_id: str = ""
    configuration_id: str = "default"


@dataclass(frozen=True)
class PerformanceTable:
    """Structured table of one indicator."""

    indicador: str
    sentido: Sense
    moeas: tuple[str, ...]
    rows: tuple[PerformanceRow, ...]


@dataclass(frozen=True)
class RankComparison:
    """Nemenyi comparison between two MOEAs."""

    left: str
    right: str
    absolute_difference: float
    significant: bool


@dataclass(frozen=True)
class GlobalRankSummary:
    """Global per-indicator ranking and complete-block tests."""

    indicador: str
    sentido: Sense
    moeas: tuple[str, ...]
    candidate_id: str
    configuration_id: str
    scenario_ranks: tuple[tuple[tuple[str, int, int], dict[str, int]], ...]
    average_ranks: dict[str, float]
    friedman_statistic: float
    friedman_p_value: float
    critical_difference: float
    nemenyi: tuple[RankComparison, ...]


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
) -> list[tuple[str, int, int, str, str, float, int, str, str]]:
    """Rank scoped MOEAs by mean, 1 = best, stable ties like R.

    Returns tuples ``(mop, m, N, indicador, moea, media, rank, candidate,
    configuration)``. The first seven fields preserve the legacy tuple layout.
    """
    groups: dict[tuple[str, int, int, str, str, str], list[tuple[str, float]]] = {}
    for item in resultados:
        key = (
            item.mop,
            item.m,
            item.N,
            item.indicador,
            item.candidate_id,
            item.configuration_id,
        )
        groups.setdefault(key, []).append((item.moea, float(mean(item.valores))))
    rows = []
    for (mop, m, n_pob, indicador, candidate, configuration), items in groups.items():
        sentido = CATALOGO[indicador].sentido
        ordered = sorted(items, key=lambda pair: pair[1], reverse=(sentido == "max"))
        for position, (moea, media) in enumerate(ordered, start=1):
            rows.append(
                (
                    mop,
                    m,
                    n_pob,
                    indicador,
                    moea,
                    media,
                    position,
                    candidate,
                    configuration,
                )
            )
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

    groups: dict[tuple[str, int, int, str, str, str], dict[str, list[float]]] = {}
    for item in resultados:
        key = (
            item.mop,
            item.m,
            item.N,
            item.indicador,
            item.candidate_id,
            item.configuration_id,
        )
        groups.setdefault(key, {}).setdefault(item.moea, []).extend(item.valores)
    rows: list[dict[str, object]] = []
    for (
        mop,
        m,
        n_pob,
        indicador,
        candidate,
        configuration,
    ), por_moea in groups.items():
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
                    "candidate_id": candidate,
                    "configuration_id": configuration,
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
    values_by_key = {
        (
            item.mop,
            item.m,
            item.N,
            item.candidate_id,
            item.configuration_id,
            item.moea,
        ): item.valores
        for item in subset
    }
    deviations = {key: aggregate(values)[1] for key, values in values_by_key.items()}
    stats: dict[tuple[str, int, int, str, str, str], CellStats] = {}
    for (
        mop,
        m,
        n_pob,
        _,
        moea,
        media,
        rank,
        candidate,
        configuration,
    ) in rank_runs(subset):
        key = (mop, m, n_pob, candidate, configuration, moea)
        stats[key] = CellStats(
            media=media,
            desv=deviations[key],
            n=len(values_by_key[key]),
            rank=rank,
            sig=False,
        )
    significant_pairs = {
        (
            row["mop"],
            row["m"],
            row["N"],
            row["candidate_id"],
            row["configuration_id"],
            row["rival"],
        )
        for row in significance(subset)
        if row["significativo"]
    }
    combos = sorted(
        {
            (
                item.mop,
                item.m,
                item.N,
                item.candidate_id,
                item.configuration_id,
            )
            for item in subset
        }
    )
    rows = []
    for mop, m, n_pob, candidate, configuration in combos:
        cells: dict[str, CellStats | None] = {}
        for moea in moeas:
            cell = stats.get((mop, m, n_pob, candidate, configuration, moea))
            if cell is None:
                cells[moea] = None
            else:
                cells[moea] = CellStats(
                    media=cell.media,
                    desv=cell.desv,
                    n=cell.n,
                    rank=cell.rank,
                    sig=(
                        mop,
                        m,
                        n_pob,
                        candidate,
                        configuration,
                        moea,
                    )
                    in significant_pairs,
                )
        rows.append(
            PerformanceRow(
                mop,
                m,
                n_pob,
                cells,
                candidate,
                configuration,
            )
        )
    return PerformanceTable(ind_id, sentido, moeas, tuple(rows))


def _esc(texto: str) -> str:
    """Escape LaTeX special characters in names (e.g. Two_Arch2)."""
    return re.sub(r"([&%#_])", r"\\\1", str(texto))


def _cell_latex(cell: CellStats | None, width: str = "2.55cm") -> str:
    if cell is None:
        return " & N/A"
    mark = "\\#" if (cell.rank != 1 and cell.sig) else ""
    body = (
        f"\\parbox{{{width}}}{{\\centering {cell.media:.3e}{mark}"
        f"\\\\ ({cell.desv:.3e}; n={cell.n}; rank={cell.rank})}}"
    )
    if cell.rank == 1:
        return " & \\cellcolor[gray]{0.5} " + body
    if cell.rank == 2:
        return " & \\cellcolor[gray]{0.8} " + body
    return " & " + body


def render_latex(table: PerformanceTable, caption: str, label: str) -> str:
    """Render mean, sample SD, per-row rank and average-rank headers.

    Requires ``longtable``, ``multirow``, and ``colortbl``; wide tables also
    require ``pdflscape``.
    """
    # N is the source POF row count in the MOEA Benchmark protocol.
    wide = len(table.moeas) > 6
    candidate_width = "1.85cm" if wide else "2.65cm"
    cell_width = "1.65cm" if wide else "2.55cm"
    mop_width = "4.2cm" if wide else "5.0cm"
    ncols = 3 + len(table.moeas)
    avg_ranks = average_rank(table)
    moea_headers = "".join(
        f" & \\parbox{{{candidate_width}}}{{\\centering{{\\bf "
        + _esc(moea)
        + "}"
        + r"\\"
        + f"avg. rank={avg_ranks[moea]:.2f}"
        + "}"
        for moea in table.moeas
    )
    lines = [
        f"% Tabla de desempeno: {CATALOGO[table.indicador].nombre} "
        f"(sentido: {table.sentido})",
        *(
            ["\\begin{landscape}", "\\scriptsize", "\\setlength{\\tabcolsep}{2pt}"]
            if wide
            else []
        ),
        f"\\begin{{longtable}}{{|p{{{mop_width}}}|c|c|"
        + f"p{{{candidate_width}}}|" * len(table.moeas)
        + "}",
        f"\\caption{{{caption}}}\\label{{{label}}} " + r"\\",
        "\\hline",
        "{\\bf MOP} & {\\bf m} & {\\bf N}"
        + moea_headers
        + " \\\\",
        "\\hline",
        "\\endfirsthead",
        "\\hline",
        "{\\bf MOP} & {\\bf m} & {\\bf N}"
        + moea_headers
        + " \\\\",
        "\\hline",
        "\\endhead",
    ]
    blocks: list[tuple[tuple[str, int, str, str], list[PerformanceRow]]] = []
    for row in table.rows:
        key = (row.mop, row.m, row.candidate_id, row.configuration_id)
        if blocks and blocks[-1][0] == key:
            blocks[-1][1].append(row)
        else:
            blocks.append((key, [row]))
    for (mop, m, candidate, configuration), rows in blocks:
        size = len(rows)
        for index, row in enumerate(rows):
            if index == 0:
                prefix = (
                    f"\\multirow{{{size}}}{{*}}{{\\parbox{{{mop_width}}}"
                    "{\\raggedright "
                    + _esc(_display_mop(mop))
                    + "}}"
                    f" & \\multirow{{{size}}}{{*}}{{{m}}} & {row.N}"
                )
            else:
                prefix = f"& & {row.N}"
            cells = "".join(
                _cell_latex(row.cells.get(moea), cell_width) for moea in table.moeas
            )
            lines.append(f"{prefix}{cells} \\\\ \\cline{{3-{ncols}}}")
        lines.append("\\hline")
        lines.append("\\hline")
    lines += [
        "\\hline",
        "\\end{longtable}",
    ]
    if wide:
        lines.append("\\end{landscape}")
    return "\n".join(lines)


def _display_mop(value: str) -> str:
    """Collapse an accidental repeated KC namespace for display only."""
    text = str(value)
    while text.casefold().startswith("kc:kc:"):
        text = text[3:]
    return text


def render_csv(table: PerformanceTable) -> str:
    """Long/tidy CSV: one row per (MOP, m, N, MOEA) cell."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    scoped = _has_scope(table)
    header = ["MOP", "m", "N"]
    if scoped:
        header.extend(["candidate", "configuration"])
    header.extend(["MOEA", "media", "desv", "n", "rank", "sig"])
    writer.writerow(header)
    for row in table.rows:
        for moea in table.moeas:
            cell = row.cells.get(moea)
            prefix = [row.mop, row.m, row.N]
            if scoped:
                prefix.extend([row.candidate_id, row.configuration_id])
            prefix.append(moea)
            if cell is None:
                writer.writerow([*prefix, "", "", "", "", ""])
            else:
                writer.writerow(
                    [
                        *prefix,
                        f"{cell.media:.6e}",
                        f"{cell.desv:.6e}",
                        cell.n,
                        cell.rank,
                        cell.sig,
                    ]
                )
    return buffer.getvalue()


def render_markdown(table: PerformanceTable) -> str:
    """Markdown table with the best mean of each row in bold."""
    scoped = _has_scope(table)
    columns = ["MOP", "m", "N"]
    if scoped:
        columns.extend(["Candidate", "Configuration"])
    avg_ranks = average_rank(table)
    columns.extend(
        f"{moea} (avg. rank={avg_ranks[moea]:.2f})" for moea in table.moeas
    )
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in table.rows:
        values = [row.mop, str(row.m), str(row.N)]
        if scoped:
            values.extend([row.candidate_id, row.configuration_id])
        for moea in table.moeas:
            cell = row.cells.get(moea)
            if cell is None:
                values.append("N/A")
            else:
                mark = " #" if cell.rank != 1 and cell.sig else ""
                text = (
                    f"{cell.media:.3e}{mark} "
                    f"({cell.desv:.3e}; n={cell.n}; rank={cell.rank})"
                )
                values.append(f"**{text}**" if cell.rank == 1 else text)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _has_scope(table: PerformanceTable) -> bool:
    return any(row.candidate_id for row in table.rows)


def average_rank(table: PerformanceTable) -> dict[str, float]:
    """Mean rank per MOEA (the ``*_avgRank.txt`` of the R script)."""
    ranks: dict[str, list[int]] = {moea: [] for moea in table.moeas}
    for row in table.rows:
        for moea, cell in row.cells.items():
            if cell is not None:
                ranks[moea].append(cell.rank)
    return {moea: float(mean(values)) for moea, values in ranks.items() if values}


def global_rank_summary(
    resultados: Sequence[IndicatorRun],
    ind_id: str,
    alpha: float = ALPHA,
    *,
    candidate_id: str | None = None,
    configuration_id: str | None = None,
) -> GlobalRankSummary:
    """Compute Friedman/Nemenyi statistics over complete MOP scenarios.

    Each ``(MOP, m, N)`` is a block. Only blocks containing every MOEA are
    included, so the Friedman test and Nemenyi critical difference operate on
    a balanced matrix. This function is intentionally indicator-specific;
    callers should invoke it separately for ``HV`` and ``Riesz``.
    """
    subset = indicator_runs(resultados, ind_id)
    if not subset:
        raise ValueError(f"no runs recorded for indicator '{ind_id}'")
    scopes = {(item.candidate_id, item.configuration_id) for item in subset}
    if candidate_id is None and configuration_id is None:
        if len(scopes) != 1:
            raise ValueError(
                "global ranking requires one candidate/configuration scope"
            )
        candidate_id, configuration_id = next(iter(scopes))
    else:
        candidate_id = "" if candidate_id is None else candidate_id
        configuration_id = "default" if configuration_id is None else configuration_id
    subset = [
        item
        for item in subset
        if item.candidate_id == candidate_id
        and item.configuration_id == configuration_id
    ]
    if not subset:
        raise ValueError("requested candidate/configuration scope has no runs")
    sentido = CATALOGO[ind_id].sentido
    available = tuple(dict.fromkeys(item.moea for item in subset))
    grouped: dict[tuple[str, int, int], dict[str, float]] = {}
    for item in subset:
        grouped.setdefault((item.mop, item.m, item.N), {})[item.moea] = float(
            mean(item.valores)
        )
    scenarios = tuple(
        sorted(
            (scenario, values)
            for scenario, values in grouped.items()
            if set(values) == set(available)
        )
    )
    if len(available) < 2 or len(scenarios) < MIN_GLOBAL_SCENARIOS:
        raise ValueError("Friedman/Nemenyi requires two MOEAs and two scenarios")

    scenario_ranks: list[tuple[tuple[str, int, int], dict[str, int]]] = []
    rank_matrix: dict[str, list[int]] = {moea: [] for moea in available}
    for scenario, values in scenarios:
        ordered = sorted(
            available,
            key=lambda moea: (
                -values[moea] if sentido == "max" else values[moea],
                available.index(moea),
            ),
        )
        ranks = {moea: rank for rank, moea in enumerate(ordered, start=1)}
        scenario_ranks.append((scenario, ranks))
        for moea in available:
            rank_matrix[moea].append(ranks[moea])

    average_ranks = {moea: float(mean(ranks)) for moea, ranks in rank_matrix.items()}
    from scipy.stats import friedmanchisquare, studentized_range

    moea_count = len(available)
    if moea_count >= MIN_FRIEDMAN_TREATMENTS:
        statistic, p_value = friedmanchisquare(
            *(rank_matrix[moea] for moea in available)
        )
    else:
        # SciPy's Friedman implementation requires at least three treatments;
        # the rank matrix and Nemenyi comparison remain meaningful for two.
        statistic, p_value = math.nan, math.nan
    scenario_count = len(scenarios)
    critical_quantile = float(studentized_range.ppf(1.0 - alpha, moea_count, math.inf))
    # Demsar/Nemenyi: q_alpha / sqrt(2) * sqrt(k(k+1)/(6N)).
    critical_difference = (critical_quantile / math.sqrt(2.0)) * math.sqrt(
        moea_count * (moea_count + 1) / (NEMENYI_VARIANCE_FACTOR * scenario_count)
    )
    nemenyi = tuple(
        RankComparison(
            left=available[left_index],
            right=available[right_index],
            absolute_difference=abs(
                average_ranks[available[left_index]]
                - average_ranks[available[right_index]]
            ),
            significant=(
                abs(
                    average_ranks[available[left_index]]
                    - average_ranks[available[right_index]]
                )
                > critical_difference
            ),
        )
        for left_index in range(moea_count)
        for right_index in range(left_index + 1, moea_count)
    )
    return GlobalRankSummary(
        indicador=ind_id,
        sentido=sentido,
        moeas=available,
        candidate_id=candidate_id,
        configuration_id=configuration_id,
        scenario_ranks=tuple(scenario_ranks),
        average_ranks=average_ranks,
        friedman_statistic=float(statistic),
        friedman_p_value=float(p_value),
        critical_difference=float(critical_difference),
        nemenyi=nemenyi,
    )


def render_global_rank_markdown(summary: GlobalRankSummary) -> str:
    """Render one indicator's global rank summary for human inspection."""
    lines = [
        f"# Global ranks: {summary.indicador}",
        "",
        f"- Direction: `{summary.sentido}`",
        f"- Candidate: `{summary.candidate_id or 'unscoped'}`",
        f"- Configuration: `{summary.configuration_id}`",
        f"- Friedman statistic: `{summary.friedman_statistic:.6g}`",
        f"- Friedman p-value: `{summary.friedman_p_value:.6g}`",
        f"- Critical difference: `{summary.critical_difference:.6g}`",
        "",
        "| MOEA | Average rank |",
        "|---|---:|",
    ]
    lines.extend(
        f"| {moea} | {summary.average_ranks[moea]:.6f} |" for moea in summary.moeas
    )
    lines.extend(
        ("", "| Pair | Absolute difference | Significant |", "|---|---:|:---:|")
    )
    lines.extend(
        f"| {item.left} vs {item.right} | {item.absolute_difference:.6f} | "
        f"{'yes' if item.significant else 'no'} |"
        for item in summary.nemenyi
    )
    return "\n".join(lines) + "\n"


def render_global_rank_json(summary: GlobalRankSummary) -> str:
    """Render a stable JSON representation of a global rank summary."""
    payload = {
        "indicator": summary.indicador,
        "direction": summary.sentido,
        "candidate_id": summary.candidate_id,
        "configuration_id": summary.configuration_id,
        "moeas": list(summary.moeas),
        "scenario_ranks": [
            {
                "mop": mop,
                "m": m,
                "N": population,
                "ranks": ranks,
            }
            for (mop, m, population), ranks in summary.scenario_ranks
        ],
        "average_ranks": summary.average_ranks,
        "friedman_statistic": summary.friedman_statistic,
        "friedman_p_value": summary.friedman_p_value,
        "critical_difference": summary.critical_difference,
        "nemenyi": [
            {
                "left": item.left,
                "right": item.right,
                "absolute_difference": item.absolute_difference,
                "significant": item.significant,
            }
            for item in summary.nemenyi
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def write_critical_difference_plot(
    summary: GlobalRankSummary, path: str | Path
) -> Path:
    """Write a compact critical-difference diagram for one indicator."""
    import matplotlib.pyplot as plt

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(summary.average_ranks.items(), key=lambda item: (item[1], item[0]))
    figure, axis = plt.subplots(figsize=(max(6.0, 1.7 * len(ordered)), 3.2))
    ranks = [rank for _, rank in ordered]
    axis.scatter(ranks, [0.0] * len(ranks), color="#1f4e79", zorder=3)
    for index, (moea, rank) in enumerate(ordered):
        axis.text(rank, 0.08 + (index % 2) * 0.14, moea, ha="center", va="bottom")
    y = -0.12
    for comparison in summary.nemenyi:
        if comparison.significant:
            continue
        left = summary.average_ranks[comparison.left]
        right = summary.average_ranks[comparison.right]
        axis.plot([left, right], [y, y], color="#777777", linewidth=2.0)
        y -= 0.06
    axis.set_title(
        f"{summary.indicador} critical-difference diagram "
        f"(CD = {summary.critical_difference:.4g})"
    )
    axis.set_xlabel("Average rank (lower is better)")
    axis.set_yticks([])
    axis.set_xlim(0.5, max(1.5, len(ordered) + 0.5))
    axis.grid(axis="x", alpha=0.25)
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.25, top=0.78)
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination
