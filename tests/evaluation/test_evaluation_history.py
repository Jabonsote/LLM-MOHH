"""Direct contract tests for the historical evaluation ledger."""

import numpy as np
import pytest

from mohh.evaluation import (
    EvaluationContext,
    EvaluationResult,
    HistoricalRankingLedger,
)
from mohh.ranking.archive import add_front, empty_archive


def _context(instances: tuple[str, ...] = ("train-a", "train-b")):
    return EvaluationContext("search-v1", instances, "moead", 17, "budget-3")


def _result(
    candidate_id: str,
    context: EvaluationContext,
    *,
    objectives: int = 2,
    offset: float = 0.0,
) -> EvaluationResult:
    front = np.array([[1.0 + offset, 3.0 + offset] + [2.0] * (objectives - 2)])
    return EvaluationResult(
        candidate_id,
        context,
        {instance: front for instance in context.instance_ids},
        evaluations=1,
    )


def _state(ledger: HistoricalRankingLedger):
    return {
        instance: (
            archive.context_id,
            {key: value.copy() for key, value in archive.fronts.items()},
            archive.consolidated.copy(),
            archive.nadir.copy(),
        )
        for instance, archive in ledger.archives.items()
    }


def _assert_same_state(ledger: HistoricalRankingLedger, state) -> None:
    current = _state(ledger)
    assert current.keys() == state.keys()
    for instance, expected in state.items():
        actual = current[instance]
        assert actual[0] == expected[0]
        assert actual[1].keys() == expected[1].keys()
        for candidate_id in expected[1]:
            np.testing.assert_array_equal(
                actual[1][candidate_id], expected[1][candidate_id]
            )
        np.testing.assert_array_equal(actual[2], expected[2])
        np.testing.assert_array_equal(actual[3], expected[3])


@pytest.mark.parametrize("failure", ("duplicate", "context", "dimensions"))
def test_publish_is_atomic_when_batch_contains_invalid_results(failure):
    context = _context()
    ledger = HistoricalRankingLedger(context)
    first = _result("first", context)
    if failure == "duplicate":
        batch = (first, first)
    elif failure == "context":
        other_context = EvaluationContext(
            "other",
            context.instance_ids,
            context.moea_id,
            context.seed,
            context.budget_id,
        )
        batch = (first, _result("second", other_context))
    else:
        batch = (first, _result("second", context, objectives=3))
    before = _state(ledger)

    with pytest.raises(ValueError):
        ledger.publish(batch, ("first",))

    _assert_same_state(ledger, before)
    assert not ledger.contains("first")


def test_empty_ledger_has_empty_archives_and_rejected_publication_is_atomic():
    ledger = HistoricalRankingLedger(_context())
    before = _state(ledger)

    with pytest.raises(ValueError, match="active cohort"):
        ledger.publish((), ())

    _assert_same_state(ledger, before)
    assert all(not archive.fronts for archive in ledger.archives.values())


@pytest.mark.parametrize("cohort", [(), ("not-evaluated",)])
def test_rank_rejects_empty_or_unevaluated_cohort_without_mutation(cohort):
    context = _context()
    ledger = HistoricalRankingLedger(context)
    ledger.publish((_result("known", context),), ("known",))
    before = _state(ledger)

    with pytest.raises(ValueError, match="active cohort"):
        ledger.rank(cohort)

    _assert_same_state(ledger, before)


@pytest.mark.parametrize("problem", ("instances", "context", "cohort"))
def test_restore_rejects_incoherent_archives_without_mutation(problem):
    context = _context()
    ledger = HistoricalRankingLedger(context)
    ledger.publish((_result("kept", context),), ("kept",))
    before = _state(ledger)
    archives = dict(ledger.archives)
    if problem == "instances":
        archives.pop("train-b")
    elif problem == "context":
        archives["train-a"] = add_front(
            empty_archive("unrelated-context"), "kept", np.array([[1.0, 3.0]])
        )
    else:
        archives["train-b"] = add_front(
            empty_archive(context.archive_id("train-b")),
            "different-candidate",
            np.array([[1.0, 3.0]]),
        )

    with pytest.raises(ValueError):
        ledger.restore(archives)

    _assert_same_state(ledger, before)
