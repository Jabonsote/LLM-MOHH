import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mohh.analysis.pof.benchmark_raw import (
    EXPECTED_REPETITIONS,
    BenchmarkRawRecord,
    candidate_indicator_runs,
    evaluate_raw,
    indicator_runs,
    select_raw_medians,
    validate_raw_inputs,
    write_candidate_comparison_report,
    write_prepared_pofs,
    write_raw_references,
    write_raw_report,
)
from mohh.analysis.pof.indicator_results import IndicatorResult
from mohh.analysis.pof.io import PofFile
from mohh.core.pof_format import PofMetadata


def _pof(run: int, *, space: str = "raw") -> PofFile:
    points = np.array([[0.0, 2.0], [2.0, 0.0]]) + run * 0.001
    metadata = PofMetadata(
        "P1",
        2,
        50,
        "NSGAII",
        str(run),
        "frame",
        "budget",
        "candidate",
        "cfg",
        coordinate_space=space,
    )
    return PofFile(Path(f"run-{run}.pof"), 2, 2, points, metadata)


def test_raw_protocol_allows_missing_runs_for_na_cells() -> None:
    pofs = [_pof(run) for run in EXPECTED_REPETITIONS]
    prepared = validate_raw_inputs(pofs)
    assert [item.path for item in prepared] == [item.path for item in pofs]
    assert all(
        np.array_equal(left.points, right.points)
        for left, right in zip(prepared, pofs, strict=True)
    )
    assert len(validate_raw_inputs(pofs[:-1])) == 30
    with pytest.raises(ValueError, match="coordinate_space"):
        validate_raw_inputs([_pof(0, space="normalized")])


def test_raw_protocol_preprocesses_duplicate_and_dominated_front_points() -> None:
    pofs = [_pof(run) for run in EXPECTED_REPETITIONS]
    dominated = _pof(0)
    dominated_points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    dominated = PofFile(
        dominated.path,
        3,
        2,
        dominated_points,
        dominated.metadata,
    )
    pofs[0] = dominated
    prepared = validate_raw_inputs(pofs)
    assert prepared[0].n_points == 1
    assert prepared[0].source_n_points == 3

    duplicate = _pof(0)
    duplicate_points = np.vstack((duplicate.points, duplicate.points[0]))
    pofs[0] = PofFile(
        duplicate.path,
        3,
        2,
        duplicate_points,
        duplicate.metadata,
    )
    prepared = validate_raw_inputs(pofs)
    assert prepared[0].n_points == 2
    assert prepared[0].source_n_points == 3


def test_hv_reference_uses_raw_union_before_nondominated_filtering() -> None:
    source = _pof(0)
    points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    pof = PofFile(source.path, 3, 2, points, source.metadata)

    records, references = evaluate_raw([pof], expected_repetitions=(0,))

    expected = np.array([2.2, 2.2])
    assert np.array_equal(next(iter(references.values())), expected)
    assert records[0].pof.n_points == 1
    assert np.array_equal(records[0].result.hv_reference, expected)


def test_scenario_key_uses_original_pof_row_count_not_population_or_filtered_count():
    from mohh.analysis.pof.scenarios import scenario_key

    source = _pof(0)
    points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    pof = PofFile(source.path, 3, 2, points, source.metadata)
    prepared = validate_raw_inputs([pof])[0]
    assert prepared.n_points == 1
    assert scenario_key(prepared) == ("P1", 2, 3)


def test_default_protocol_uses_design_group_and_retains_riesz() -> None:
    records, references = evaluate_raw([_pof(run) for run in EXPECTED_REPETITIONS])
    assert set(references) == {("P1", 2, 50, "NSGAII", "budget")}
    assert all(
        np.array_equal(
            record.result.hv_reference,
            references[("P1", 2, 50, "NSGAII", "budget")],
        )
        for record in records
    )
    assert all(
        record.result.riesz_definition == "riesz_potential_energy_log1p_raw"
        for record in records
    )
    assert all(
        set(record.result.indicator_values) == {"HV", "Riesz"} for record in records
    )


def test_raw_median_selection_uses_hv() -> None:
    pofs = [_pof(run) for run in EXPECTED_REPETITIONS]
    records: list[BenchmarkRawRecord] = []
    for run, pof in enumerate(pofs):
        records.append(
            BenchmarkRawRecord(
                pof=pof,
                result=IndicatorResult(
                    hv=float(run),
                    riesz_energy=float(30 - run),
                    n_points=2,
                    n_obj=2,
                ),
            )
        )
    medians = {
        median.indicator: median.repetition for median in select_raw_medians(records)
    }
    assert medians == {"HV": 15, "Riesz": 15}


def test_raw_median_uses_lower_position_for_even_samples() -> None:
    records = []
    for run in range(4):
        pof = _pof(run)
        records.append(
            BenchmarkRawRecord(
                pof=pof,
                result=IndicatorResult(
                    hv=float(run),
                    riesz_energy=float(run),
                    n_points=2,
                    n_obj=2,
                ),
            )
        )
    medians = {
        median.indicator: median.repetition for median in select_raw_medians(records)
    }
    assert medians == {"HV": 1, "Riesz": 1}


def test_indicator_runs_keeps_all_31_repetitions_in_one_cell() -> None:
    records, _ = evaluate_raw([_pof(run) for run in EXPECTED_REPETITIONS])
    runs = indicator_runs(records)
    assert len(runs) == 2
    assert {(run.moea, run.indicador) for run in runs} == {
        ("NSGAII", "HV"),
        ("NSGAII", "Riesz"),
    }
    assert all(len(run.valores) == 31 for run in runs)


def test_candidate_report_sorts_paired_repetitions_and_moea_report_is_sorted() -> None:
    records, _ = evaluate_raw([_pof(2), _pof(0), _pof(1)])
    values = [record.result.hv for record in records]
    candidate = candidate_indicator_runs(iter(records))["NSGAII"][0]
    evaluator = indicator_runs(iter(records))[0]
    assert (candidate.indicador, candidate.moea) == ("HV", "candidate")
    assert candidate.valores == (values[1], values[2], values[0])
    assert (evaluator.indicador, evaluator.moea) == ("HV", "NSGAII")
    assert evaluator.valores == (values[1], values[2], values[0])


def test_candidate_tables_keep_configurations_separate() -> None:
    pofs = []
    for configuration in ("cfg-a", "cfg-b"):
        for run in EXPECTED_REPETITIONS:
            source = _pof(run)
            pofs.append(
                PofFile(
                    source.path,
                    source.n_points,
                    source.n_obj,
                    source.points,
                    replace(source.metadata, configuration_id=configuration),
                )
            )
    records, _ = evaluate_raw(pofs)
    runs = candidate_indicator_runs(records)["NSGAII"]
    assert {(run.configuration_id, run.indicador) for run in runs} == {
        ("cfg-a", "HV"),
        ("cfg-a", "Riesz"),
        ("cfg-b", "HV"),
        ("cfg-b", "Riesz"),
    }
    assert all(len(run.valores) == 31 for run in runs)


def test_raw_report_writes_2d_figure_families(tmp_path) -> None:
    records, references = evaluate_raw([_pof(run) for run in EXPECTED_REPETITIONS])
    written = write_raw_report(
        records,
        references,
        tmp_path,
        candidate_id="candidate",
        configuration_id="cfg",
    )
    figures = written["figures"]
    assert any(
        path.name == "boxplot.png" for paths in figures.values() for path in paths
    )
    assert any(
        path.name == "heatmap.png" for paths in figures.values() for path in paths
    )
    assert any(
        path.name == "bubble.png" for paths in figures.values() for path in paths
    )
    assert any(
        path.name == "scatter-2d.png" for paths in figures.values() for path in paths
    )
    assert any(
        path.name == "parallel-coordinates.png"
        for paths in figures.values()
        for path in paths
    )
    assert any(path.name == "radar.png" for paths in figures.values() for path in paths)


def test_report_persists_prepared_pofs_separately(tmp_path) -> None:
    records, _ = evaluate_raw([_pof(run) for run in EXPECTED_REPETITIONS])
    paths = write_prepared_pofs(records, tmp_path / "prepared-pofs")
    assert len(paths) == 31
    from mohh.analysis.pof.io import read_pof

    assert read_pof(paths[0]).metadata.artifact_kind == "consolidated"
    content = paths[0].read_text()
    assert content.count("\n") == records[0].pof.n_points + 1
    for path, record in zip(paths, records, strict=True):
        saved = read_pof(path)
        assert saved.metadata == replace(
            record.pof.metadata, artifact_kind="consolidated"
        )
        # The POF contract writes six decimals in scientific notation.
        expected = [[float(f"{x:.6e}") for x in row] for row in record.pof.points]
        np.testing.assert_array_equal(saved.points, expected)


def test_candidate_comparison_uses_operator_as_treatment(tmp_path) -> None:
    pofs = []
    for candidate in ("generated", "cx"):
        for run in EXPECTED_REPETITIONS:
            source = _pof(run)
            metadata = replace(source.metadata, candidate_id=candidate)
            pofs.append(
                PofFile(
                    source.path, source.n_points, source.n_obj, source.points, metadata
                )
            )
    records, references = evaluate_raw(pofs)
    write_candidate_comparison_report(
        records,
        references,
        tmp_path,
        expected_repetitions=EXPECTED_REPETITIONS,
    )
    table = (tmp_path / "tables" / "NSGAII" / "hv-performance.md").read_text()
    assert "generated" in table and "cx" in table
    assert (tmp_path / "figures" / "NSGAII" / "HV" / "boxplot.png").exists()


def test_raw_reference_metadata_describes_moea_benchmark(tmp_path) -> None:
    path = write_raw_references(
        {("P1", 2, 50, "", "budget"): np.array([3.0, 4.0])},
        tmp_path,
        grouping="moea-benchmark",
    )
    payload = json.loads(path.read_text())
    assert payload["moeas_benchmark_raw_v2_with_riesz"]["hv_formula"] == (
        "nadir + 0.1 * (nadir - ideal)"
    )
    assert payload["moeas_benchmark_raw_v2_with_riesz"]["riesz_definition"] == (
        "riesz_potential_energy_log1p_raw"
    )


def test_raw_reference_metadata_uses_declared_repetitions(tmp_path) -> None:
    path = write_raw_references(
        {("P1", 2, 50, "", "budget"): np.array([3.0, 4.0])},
        tmp_path,
        expected_repetitions=(0, 1, 2),
        grouping="moea-benchmark",
    )
    payload = json.loads(path.read_text())
    assert payload["moeas_benchmark_raw_v2_with_riesz"]["expected_repetitions"] == [
        0,
        1,
        2,
    ]


def test_design_group_compares_different_pof_point_counts() -> None:
    first = _pof(0)
    first = PofFile(
        first.path,
        1,
        2,
        np.array([[0.0, 1.0]]),
        replace(first.metadata, candidate_id="one-point"),
    )
    second = _pof(0)
    second = PofFile(
        second.path,
        2,
        2,
        np.array([[1.0, 0.0], [0.5, 0.5]]),
        replace(second.metadata, candidate_id="two-points"),
    )

    design_records, design_references = evaluate_raw(
        [first, second], expected_repetitions=(0,), grouping="design"
    )
    assert len(design_references) == 1
    assert {
        run.N
        for runs in candidate_indicator_runs(design_records).values()
        for run in runs
    } == {50}
    assert all(
        np.array_equal(
            record.result.hv_reference, next(iter(design_references.values()))
        )
        for record in design_records
    )

    benchmark_records, benchmark_references = evaluate_raw(
        [first, second],
        expected_repetitions=(0,),
        grouping="moea-benchmark",
    )
    assert len(benchmark_references) == 2
    assert {
        run.N
        for runs in candidate_indicator_runs(benchmark_records).values()
        for run in runs
    } == {1, 2}
