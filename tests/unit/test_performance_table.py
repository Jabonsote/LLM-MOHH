"""Ported performance tables: HV/Riesz rows, ranks, significance and renderings."""

from math import sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import studentized_range

from mohh.analysis.pof.indicators import IndicatorResult
from mohh.analysis.pof.io import PofFile
from mohh.analysis.pof.performance_table import (
    IndicatorRun,
    average_rank,
    global_rank_summary,
    performance_table,
    rank_runs,
    render_csv,
    render_latex,
    render_markdown,
    significance,
)
from mohh.analysis.pof.report import (
    build_performance_tables,
    runs_from_indicator_values,
    write_global_rank_reports,
)
from mohh.core.pof_format import PofMetadata


def _runs(indicator: str, moea: str, values: tuple[float, ...]) -> IndicatorRun:
    return IndicatorRun("P1", 2, 10, moea, indicator, values)


HV_RUNS = [
    _runs("HV", "A", (0.9, 0.8, 0.85)),
    _runs("HV", "B", (0.5, 0.4, 0.45)),
    _runs("HV", "C", (0.1, 0.2, 0.15)),
]
RIESZ_RUNS = [
    _runs("Riesz", "A", (5.0, 6.0, 5.5)),
    _runs("Riesz", "B", (1.0, 1.5, 1.2)),
    _runs("Riesz", "C", (2.0, 2.5, 2.2)),
]


def test_hv_rank_is_descending() -> None:
    ranks = {(row[4]): row[6] for row in rank_runs(HV_RUNS)}
    assert ranks == {"A": 1, "B": 2, "C": 3}


def test_riesz_rank_is_ascending() -> None:
    ranks = {(row[4]): row[6] for row in rank_runs(RIESZ_RUNS)}
    assert ranks == {"B": 1, "C": 2, "A": 3}


def test_ties_break_by_declaration_order() -> None:
    tied = [_runs("HV", "A", (0.5,)), _runs("HV", "B", (0.5,))]
    ranks = [(row[4], row[6]) for row in rank_runs(tied)]
    assert ranks == [("A", 1), ("B", 2)]


def test_significance_compares_the_winner_against_each_rival() -> None:
    rows = significance(HV_RUNS)
    assert {row["rival"] for row in rows} == {"B", "C"}
    assert all(row["ganador"] == "A" for row in rows)
    assert all(row["sentido"] == "max" for row in rows)


def test_significance_skips_single_moea_groups() -> None:
    assert significance([_runs("HV", "A", (0.5,))]) == []


def test_performance_table_has_one_row_and_three_cells() -> None:
    table = performance_table(HV_RUNS, "HV")
    assert table.sentido == "max"
    assert table.moeas == ("A", "B", "C")
    assert len(table.rows) == 1
    row = table.rows[0]
    assert row.cells["A"].rank == 1
    assert row.cells["A"].media == pytest.approx(0.85)
    assert row.cells["A"].n == 3
    assert row.cells["B"].rank == 2


def test_average_rank_matches_the_rank_means() -> None:
    table = performance_table(RIESZ_RUNS, "Riesz")
    assert average_rank(table) == {"A": 3.0, "B": 1.0, "C": 2.0}


def test_global_rank_summary_is_computed_per_indicator() -> None:
    runs = [
        IndicatorRun("P1", 2, 10, "A", "HV", (0.9, 0.8)),
        IndicatorRun("P1", 2, 10, "B", "HV", (0.5, 0.4)),
        IndicatorRun("P2", 3, 20, "A", "HV", (0.7, 0.6)),
        IndicatorRun("P2", 3, 20, "B", "HV", (0.6, 0.5)),
        IndicatorRun("P1", 2, 10, "A", "Riesz", (1.0, 2.0)),
        IndicatorRun("P1", 2, 10, "B", "Riesz", (3.0, 4.0)),
        IndicatorRun("P2", 3, 20, "A", "Riesz", (2.0, 3.0)),
        IndicatorRun("P2", 3, 20, "B", "Riesz", (1.0, 2.0)),
    ]

    hv = global_rank_summary(runs, "HV")
    riesz = global_rank_summary(runs, "Riesz")

    assert hv.average_ranks == {"A": 1.0, "B": 2.0}
    assert riesz.average_ranks == {"A": 1.5, "B": 1.5}
    assert hv.indicador == "HV"
    assert riesz.sentido == "min"
    assert len(hv.nemenyi) == 1


def test_global_rank_summary_uses_nemenyi_sqrt_two_factor() -> None:
    runs = [
        IndicatorRun("P1", 2, 10, "A", "HV", (0.9,)),
        IndicatorRun("P1", 2, 10, "B", "HV", (0.5,)),
        IndicatorRun("P2", 2, 10, "A", "HV", (0.8,)),
        IndicatorRun("P2", 2, 10, "B", "HV", (0.4,)),
    ]
    summary = global_rank_summary(runs, "HV")
    q = float(studentized_range.ppf(0.95, 2, np.inf))
    expected = q / sqrt(2.0) * sqrt(2.0 * 3.0 / (6.0 * 2.0))
    assert summary.critical_difference == pytest.approx(expected)


def test_latex_rendering_keeps_the_reference_marks() -> None:
    latex = render_latex(performance_table(HV_RUNS, "HV"), "cap", "lab")
    assert "\\cellcolor[gray]{0.5}" in latex  # rank 1
    assert "\\cellcolor[gray]{0.8}" in latex  # rank 2
    assert "\\multirow{1}" in latex
    assert "\\caption{cap}" in latex and "\\label{lab}" in latex
    assert "\\begin{longtable}{|p{5.0cm}|c|c|p{2.65cm}|" in latex
    assert "\\parbox{2.65cm}" in latex
    assert "\\parbox{2.55cm}" in latex
    assert "{\\bf MOP} & {\\bf m} & {\\bf N}" in latex
    assert "& 10 &" in latex
    assert "Candidate" not in latex
    assert "Configuration" not in latex
    assert "avg. rank=" in latex


def test_latex_marks_missing_moea_as_na() -> None:
    table = performance_table(
        [
            *HV_RUNS[:2],
            IndicatorRun("P2", 2, 10, "C", "HV", (0.2, 0.3)),
        ],
        "HV",
    )
    latex = render_latex(table, "cap", "lab")
    assert "N/A" in latex


def test_csv_and_markdown_renderings() -> None:
    table = performance_table(HV_RUNS, "HV")
    csv_text = render_csv(table)
    assert csv_text.splitlines()[0] == "MOP,m,N,MOEA,media,desv,n,rank,sig"
    assert len(csv_text.splitlines()) == 1 + 3
    markdown = render_markdown(table)
    assert markdown.splitlines()[0].startswith(
        "| MOP | m | N | A (avg. rank=1.00) | B (avg. rank=2.00) | C (avg. rank=3.00) |"
    )
    assert "**" in markdown  # best cell in bold


def test_unknown_indicator_is_rejected() -> None:
    with pytest.raises(KeyError):
        performance_table(HV_RUNS, "NOPE")


def test_runs_from_pofs_use_explicit_metadata_only() -> None:
    metadata = PofMetadata("P1", 2, 105, "A", "0", "all", "budget", "candidate")
    points = np.array([[0.1, 0.9], [0.9, 0.1]])
    with_metadata = PofFile(Path("ignored.pof"), 2, 2, points, metadata)
    legacy = PofFile(Path("MOEAD_P1_02D_N999_R1.pof"), 2, 2, points)
    results = [
        IndicatorResult(hv=0.9, riesz_energy=5.0, n_points=2, n_obj=2),
        IndicatorResult(hv=0.1, riesz_energy=9.0, n_points=2, n_obj=2),
    ]
    runs = runs_from_indicator_values([with_metadata, legacy], results)
    assert {(run.indicador, run.moea, run.N) for run in runs} == {
        ("HV", "A", 105),
        ("Riesz", "A", 105),
    }
    tables = build_performance_tables([with_metadata, legacy], results)
    assert set(tables) == {"HV", "Riesz"}
    assert tables["HV"].rows[0].cells["A"].media == pytest.approx(0.9)


def test_runs_from_pofs_groups_all_repetitions_per_indicator() -> None:
    pofs = []
    results = []
    for run_id in ("10", "2", "1"):
        metadata = PofMetadata("P1", 2, 105, "A", run_id, "all", "budget", "candidate")
        pofs.append(
            PofFile(
                Path(f"run-{run_id}.pof"),
                2,
                2,
                np.array([[0.1, 0.9], [0.9, 0.1]]),
                metadata,
            )
        )
        results.append(
            IndicatorResult(
                hv=float(run_id),
                riesz_energy=float(run_id) + 100.0,
                n_points=2,
                n_obj=2,
            )
        )

    runs = runs_from_indicator_values(pofs, results)

    assert [(run.indicador, run.valores) for run in runs] == [
        ("HV", (1.0, 2.0, 10.0)),
        ("Riesz", (101.0, 102.0, 110.0)),
    ]


def test_runs_and_tables_keep_candidate_configuration_scopes_separate() -> None:
    points = np.array([[0.1, 0.9], [0.9, 0.1]])
    pofs = []
    results = []
    for candidate, configuration, value in (
        ("candidate-a", "config-a", 0.8),
        ("candidate-b", "config-b", 0.6),
    ):
        metadata = PofMetadata(
            "P1",
            2,
            105,
            "A",
            "1",
            "all",
            "budget",
            candidate,
            configuration,
        )
        pofs.append(PofFile(Path(f"{candidate}.pof"), 2, 2, points, metadata))
        results.append(
            IndicatorResult(
                hv=value,
                riesz_energy=10.0 - value,
                n_points=2,
                n_obj=2,
            )
        )

    runs = runs_from_indicator_values(pofs, results)
    hv_runs = [run for run in runs if run.indicador == "HV"]
    assert {(run.candidate_id, run.configuration_id) for run in hv_runs} == {
        ("candidate-a", "config-a"),
        ("candidate-b", "config-b"),
    }

    table = performance_table(hv_runs, "HV")
    assert len(table.rows) == 2
    assert {(row.candidate_id, row.configuration_id) for row in table.rows} == {
        ("candidate-a", "config-a"),
        ("candidate-b", "config-b"),
    }


def test_indicator_result_keeps_future_indicators_in_generic_mapping() -> None:
    result = IndicatorResult(
        hv=0.8,
        riesz_energy=2.0,
        n_points=2,
        n_obj=2,
        indicator_values={"Novel": 1.25},
    )

    assert dict(result.indicator_values) == {"HV": 0.8, "Riesz": 2.0, "Novel": 1.25}


def test_global_rank_reports_are_separate_for_hv_and_riesz(tmp_path: Path) -> None:
    runs = []
    for mop, population in (("P1", 10), ("P2", 20)):
        for moea, hv, riesz in (("A", 0.8, 1.0), ("B", 0.6, 2.0)):
            runs.extend(
                (
                    IndicatorRun(mop, 2, population, moea, "HV", (hv, hv + 0.01)),
                    IndicatorRun(
                        mop, 2, population, moea, "Riesz", (riesz, riesz + 0.1)
                    ),
                )
            )

    written = write_global_rank_reports(runs, tmp_path)

    assert set(written) == {"HV::default", "Riesz::default"}
    assert written["HV::default"]["plot"].name == "hv-global-ranks-cd.png"
    assert written["Riesz::default"]["plot"].name == "riesz-global-ranks-cd.png"
    assert written["HV::default"]["plot"].exists()
    assert written["Riesz::default"]["plot"].exists()
