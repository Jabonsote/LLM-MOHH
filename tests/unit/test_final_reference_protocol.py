from pathlib import Path

import numpy as np

from mohh.analysis.pof.benchmark_raw import evaluate_raw
from mohh.analysis.pof.io import PofFile
from mohh.core.pof_format import PofMetadata


def test_moea_benchmark_reference_uses_raw_union_before_front_filtering() -> None:
    metadata = PofMetadata("P1", 2, 105, "NSGAII", "0", "all", "budget", "GE-M")
    points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    pof = PofFile(Path("run.pof"), 3, 2, points, metadata)

    records, references = evaluate_raw(
        [pof], expected_repetitions=(0,), grouping="moea-benchmark"
    )

    expected = np.array([2.2, 2.2])
    assert np.array_equal(next(iter(references.values())), expected)
    assert records[0].pof.n_points == 1
    assert np.array_equal(records[0].result.hv_reference, expected)
