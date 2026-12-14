from pathlib import Path

import numpy as np
import pytest

from mohh.analysis.pof.benchmark_raw import (
    EXPECTED_REPETITIONS,
    BenchmarkRawRecord,
    evaluate_raw,
    indicator_runs,
    select_raw_medians,
    validate_raw_inputs,
)
from mohh.analysis.pof.indicator_results import IndicatorResult
from mohh.analysis.pof.io import PofFile
from mohh.core.pof_format import PofMetadata


def _pof(run: int, *, space: str = "raw") -> PofFile:
    points = np.array([[0.0, 2.0], [2.0, 0.0]]) + run * 0.001
    metadata = PofMetadata(
        "P1", 2, 50, "NSGAII", str(run), "frame", "budget", "candidate", "cfg",
        coordinate_space=space,
    )
    return PofFile(Path(f"run-{run}.pof"), 2, 2, points, metadata)


def test_raw_protocol_requires_exactly_31_raw_runs() -> None:
    pofs = [_pof(run) for run in EXPECTED_REPETITIONS]
    assert validate_raw_inputs(pofs) == pofs
    with pytest.raises(ValueError, match="exactly 31"):
        validate_raw_inputs(pofs[:-1])
    with pytest.raises(ValueError, match="coordinate_space"):
        validate_raw_inputs([_pof(0, space="normalized")])


def test_raw_protocol_uses_one_reference_and_raw_riesz() -> None:
    records, references = evaluate_raw([_pof(run) for run in EXPECTED_REPETITIONS])
    assert set(references) == {("P1", 2, 50)}
    assert all(
        np.array_equal(record.result.hv_reference, references[("P1", 2, 50)])
        for record in records
    )
    assert all(
        record.result.riesz_definition == "raw_pairwise_s_energy"
        for record in records
    )
    assert all(record.result.riesz_bounds is None for record in records)
    raw = records[0].result.indicator_values["Riesz"]
    assert raw > 0.0


def test_raw_median_selection_is_per_indicator() -> None:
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
        median.indicator: median.repetition
        for median in select_raw_medians(records)
    }
    assert medians == {"HV": 15, "Riesz": 15}


def test_indicator_runs_keeps_all_31_repetitions_in_one_cell() -> None:
    records, _ = evaluate_raw([_pof(run) for run in EXPECTED_REPETITIONS])
    runs = indicator_runs(records)
    assert len(runs) == 2
    assert {(run.moea, run.indicador) for run in runs} == {
        ("NSGAII", "HV"),
        ("NSGAII", "Riesz"),
    }
    assert all(len(run.valores) == 31 for run in runs)

