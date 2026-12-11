"""Shared POF format: round trip, reproducible archive and problem-agnostic build."""

import numpy as np
import pytest

from mohh.core.pof_format import (
    PofMetadata,
    pof_bytes,
    pof_from_problem,
    pof_metadata,
    pof_points,
    pof_rows,
    pof_zip,
    read_pof_zip,
)
from mohh.problems.mqap import MQAP

FRONT = np.array([[1.0, 2.0], [0.5, 3.0]])


def test_pof_round_trip_preserves_the_front():
    content = pof_bytes(FRONT)
    n, m, rows = pof_rows(content)
    assert (n, m) == (2, 2)
    assert len(rows) == 2
    np.testing.assert_allclose(pof_points(content), FRONT)


def test_pof_header_matches_the_morales_format():
    assert pof_bytes(FRONT).decode().splitlines()[0] == "# 2 2"


def test_metadata_distinguishes_points_from_population_size():
    metadata = PofMetadata(
        mop="KC10-2fl-3rl",
        n_obj=2,
        population_size=105,
        moea="moead",
        run_id="7",
        frame_id="all",
        budget_id="nominal-evaluations-52500",
        candidate_id="llamea",
    )
    content = pof_bytes(FRONT, metadata)
    assert pof_rows(content)[:2] == (2, 2)
    assert pof_metadata(content) == metadata
    assert pof_metadata(content).population_size == 105


def test_metadata_objective_count_must_match_the_front():
    metadata = PofMetadata("P", 3, 10, "moead", "0", "all", "budget", "candidate")
    with pytest.raises(ValueError, match="objective count"):
        pof_bytes(FRONT, metadata)


def test_invalid_front_is_rejected():
    with pytest.raises(ValueError, match="matrix"):
        pof_bytes(np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        pof_bytes(np.array([[1.0, np.inf]]))


def test_zip_is_reproducible_and_round_trips():
    entries = {"b.pof": pof_bytes(FRONT), "a.pof": pof_bytes(FRONT[::-1])}
    first = pof_zip(entries)
    second = pof_zip(dict(reversed(list(entries.items()))))
    assert first == second
    assert set(read_pof_zip(first)) == {"a.pof", "b.pof"}


def test_zip_rejects_invalid_members():
    with pytest.raises(ValueError, match="at least one"):
        pof_zip({})
    with pytest.raises(ValueError, match="end in .pof"):
        pof_zip({"front.txt": pof_bytes(FRONT)})
    with pytest.raises(ValueError, match="empty"):
        pof_zip({"front.pof": b""})


def test_pof_from_problem_works_for_any_problem():
    problem = MQAP(
        np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]]),
        np.array(
            [
                [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                [[0, 2, 1], [2, 0, 1], [1, 1, 0]],
            ]
        ),
    )
    solutions = np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0]])
    content = pof_from_problem(problem, solutions)
    n, m, _ = pof_rows(content)
    assert (n, m) == (3, 2)


def test_pof_from_problem_requires_a_problem():
    with pytest.raises(TypeError, match="Problem"):
        pof_from_problem(object(), np.array([[0.0]]))


def test_pof_layout_separates_raw_and_normalized_by_instance():
    from types import MappingProxyType

    import numpy as np

    from mohh.evaluation.final import FinalFrameResult, FinalMedianFront
    from mohh.experiments.final_pof import pof_layout

    front = np.array([[1.0, 2.0], [2.0, 1.0]])
    median = FinalMedianFront(
        candidate_id="pmx",
        evaluator_moea_id="moead",
        evaluation_configuration_id="cfg",
        instance_id="KC10-2fl-3rl",
        repetition=0,
        hypervolume=0.5,
        raw_front=front,
        normalized_front=front / 3.0,
    )
    frame = FinalFrameResult(
        frame_id="all",
        snapshot_id="snap",
        dataset_split="test",
        evaluator_moea_ids=("moead",),
        budget_id="nominal-evaluations-52500",
        candidate_ids=("pmx",),
        instance_bounds=MappingProxyType({"KC10-2fl-3rl": ((1.0, 1.0), (2.0, 2.0))}),
        consolidated_fronts=MappingProxyType({"KC10-2fl-3rl": front}),
        normalized_consolidated_fronts=MappingProxyType({"KC10-2fl-3rl": front / 3.0}),
        observations=(),
        scores=(),
        median_fronts=(median,),
        instance_diagnostics=MappingProxyType({}),
    )
    layout = pof_layout(frame)
    relatives = [relative for relative, _ in layout]
    budget = "nominal-evaluations-52500"
    assert all(
        relative.startswith(
            (
                f"budgets/{budget}/raw/KC10-2fl-3rl/",
                f"budgets/{budget}/norm/KC10-2fl-3rl/",
            )
        )
        for relative in relatives
    )
    assert len(relatives) == 4
    # Consolidated fronts come before median fronts within each folder.
    assert relatives[0].startswith(f"budgets/{budget}/raw/")
    assert "median" not in relatives[0]
    assert relatives[1].startswith(f"budgets/{budget}/norm/")
    assert "median" not in relatives[1]
    assert relatives[2].startswith(f"budgets/{budget}/raw/")
    assert "median" in relatives[2]
    assert relatives[3].startswith(f"budgets/{budget}/norm/")
    assert "median" in relatives[3]
    # The ZIP built from this layout round-trips every member.
    from mohh.core.pof_format import read_pof_zip

    members = read_pof_zip(pof_zip(dict(layout)))
    assert set(members) == set(relatives)
