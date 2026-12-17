from types import SimpleNamespace

import pytest

from mohh.search.llamea.priors import PriorCandidate, screen_prior_candidates


class CohortEvaluator:
    def __init__(self, scores):
        self.scores = scores
        self.cohorts = []
        self.ranking_snapshot = SimpleNamespace(snapshot_id="prior-snapshot")

    def __call__(self, subjects):
        self.cohorts.append(subjects)
        return tuple(self.scores[item.candidate_id] for item in subjects)


def test_prior_screen_uses_one_cohort_and_selects_lowest_score():
    evaluator = CohortEvaluator({"prior:a": 3.0, "prior:b": 1.0, "prior:c": 2.0})
    candidates = (
        PriorCandidate("prior:a", "source-a"),
        PriorCandidate("prior:b", "source-b"),
        PriorCandidate("prior:c", "source-c"),
    )

    selection = screen_prior_candidates(candidates, lambda item: item, evaluator)

    assert len(evaluator.cohorts) == 1
    assert tuple(item.candidate_id for item in evaluator.cohorts[0]) == (
        "prior:a",
        "prior:b",
        "prior:c",
    )
    assert selection.selected_candidate == "source-b"
    assert selection.selected_candidate_id == "prior:b"
    assert selection.snapshot_id == "prior-snapshot"
    assert tuple(item.score for item in selection.evaluations) == (3.0, 1.0, 2.0)


def test_prior_screen_breaks_score_ties_by_configuration_order():
    evaluator = CohortEvaluator({"prior:first": 1.0, "prior:second": 1.0})
    candidates = (
        PriorCandidate("prior:first", "first"),
        PriorCandidate("prior:second", "second"),
    )

    selection = screen_prior_candidates(candidates, lambda item: item, evaluator)

    assert selection.selected_candidate == "first"


@pytest.mark.parametrize(
    ("candidates", "message"),
    [
        ((PriorCandidate("only", "source"),), "at least two"),
        (
            (
                PriorCandidate("duplicate", "source-a"),
                PriorCandidate("duplicate", "source-b"),
            ),
            "IDs must be unique",
        ),
        (
            (
                PriorCandidate("first", "same-source"),
                PriorCandidate("second", "same-source"),
            ),
            "contents must be unique",
        ),
    ],
)
def test_prior_screen_rejects_incomplete_or_duplicate_pools(candidates, message):
    with pytest.raises(ValueError, match=message):
        screen_prior_candidates(candidates, lambda item: item, lambda _cohort: ())
