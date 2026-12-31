"""Known raw fronts exercise the same numerical and CSV paths as final reports."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from mohh.analysis.pof.benchmark_raw import (
    candidate_indicator_runs,
    evaluate_raw,
    write_raw_values,
)
from mohh.analysis.pof.io import parse_pof_bytes
from mohh.core.pof_format import PofMetadata, pof_bytes


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("workers", [1, 2])
def test_raw_indicators_share_a_reference_and_survive_csv_export(tmp_path, workers):
    # Each POF is filtered separately. The first contains a duplicate and a
    # dominated outlier. The other two MOEA/candidate pairs fix the maxima.
    cases = [
        ("moead", "cx", [[0, 4], [3, 0], [3, 0], [99, 99]]),
        ("nsga2", "ge", [[1, 10], [2, 11], [3, 12], [4, 13]]),
        ("moead", "ge", [[10, 1], [11, 2], [12, 3], [13, 4]]),
        ("nsga2", "cx", [[5, 5], [6, 6], [7, 7], [8, 8]]),
    ]
    pofs = []
    for moea, candidate, points in cases:
        metadata = PofMetadata(
            "P1", 2, 105, moea, "0", "all", "50k", candidate, "cfg"
        )
        pofs.append(
            parse_pof_bytes(
                Path(moea) / candidate / "run-0.pof",
                pof_bytes(np.array(points, dtype=float)),
                metadata,
            )
        )

    records, refs = evaluate_raw(pofs, expected_repetitions=(0,), workers=workers)
    assert list(refs) == [("P1", 2, 4)]
    assert refs[("P1", 2, 4)].tolist() == [11, 11]
    assert {
        run.N for runs in candidate_indicator_runs(records).values() for run in runs
    } == {4}
    assert [record.pof.n_points for record in records] == [2, 1, 1, 1]
    hv, riesz, combined = write_raw_values(iter(records), tmp_path)
    rows = _rows(combined)
    assert [row["pof"] for row in rows] == [str(pof.path) for pof in pofs]
    assert all(json.loads(row["hv_reference"]) == [11, 11] for row in rows)
    # (11 * 7) + (8 * 4). The first pair is 5 units apart, counted twice.
    assert [float(row["HV"]) for row in rows] == [109, 10, 10, 36]
    assert [float(row["Riesz"]) for row in rows] == [np.log1p(2 / 125), 0, 0, 0]
    for indicator, path in (("HV", hv), ("Riesz", riesz)):
        assert [row["value"] for row in _rows(path)] == [
            row[indicator] for row in rows
        ]
