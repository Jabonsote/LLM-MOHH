"""Tests for the provider-independent LLaMEA search core."""

from types import SimpleNamespace

import numpy as np
import pytest

from mohh.evaluation import EvaluationContext
from mohh.infrastructure import validate_source
from mohh.infrastructure.llm import MockProvider
from mohh.infrastructure.llm_contracts import LlmResponse
from mohh.moea.contracts import MoeaResult
from mohh.operators.permutation import cycle_pair, ordered_pair
from mohh.search.llamea import (
    LLaMEAConfig,
    permutation_cohort_evaluator,
    run_llamea,
)
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.provider import LlmProposalGenerator


def test_llamea_permutation_factory_uses_injected_parser_and_cohort():
    context = EvaluationContext("ctx", ("instance",), "moead", 1, "budget")
    instances = {"instance": SimpleNamespace(n_var=2, n_obj=2)}

    def run(operator, _problem, seed):
        value = 0.0 if operator is cycle_pair else 1.0
        return MoeaResult(
            front=np.array([[value, value]]),
            solutions=np.array([[0, 1]]),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=seed,
            status="completed",
        )

    scorer = permutation_cohort_evaluator(
        lambda candidate: candidate,
        instances,
        context,
        run,
    )
    scores = scorer((cycle_pair, ordered_pair))
    assert len(scores) == 2
    assert all(np.isfinite(scores))


def test_llamea_accepts_only_improvements_by_default():
    proposals = iter((3, 1, 2))
    result = run_llamea(
        4,
        LLaMEAConfig(iterations=3),
        generate=lambda _candidate, _iteration: next(proposals),
        evaluate_cohort=lambda candidates: tuple(map(float, candidates)),
    )
    assert result.incumbent == 1
    assert result.scores == (4.0, 3.0, 1.0, 1.0)
    assert result.accepted == (True, True, False)
    assert result.proposals == (3, 1, 2)


def test_llamea_can_accept_equal_scores_when_configured():
    result = run_llamea(
        1,
        LLaMEAConfig(iterations=1, accept_equal=True),
        generate=lambda _candidate, _iteration: 2,
        evaluate_cohort=lambda candidates: (1.0,) * len(candidates),
    )
    assert result.incumbent == 2
    assert result.accepted == (True,)


def test_llamea_uses_disabled_feedback_when_no_feedback_generator_is_given():
    result = run_llamea(
        1,
        LLaMEAConfig(),
        generate=lambda _candidate, _iteration: 0,
        evaluate_cohort=lambda candidates: tuple(map(float, candidates)),
    )
    assert result.feedback == (FeedbackArtifact("disabled", None, {}),)


def test_llamea_can_compare_incumbent_and_proposal_in_one_cohort():
    calls = []

    def evaluate_cohort(candidates):
        calls.append(candidates)
        return tuple(float(candidate) for candidate in candidates)

    result = run_llamea(
        4,
        LLaMEAConfig(iterations=1),
        generate=lambda _candidate, _iteration: 2,
        evaluate_cohort=evaluate_cohort,
    )
    assert result.incumbent == 2
    assert calls == [(4,), (4, 2)]
    assert result.scores == (4.0, 2.0)


def test_llamea_uses_cohort_incumbent_score_for_acceptance():
    calls = 0

    def evaluate_cohort(candidates):
        nonlocal calls
        calls += 1
        return (10.0,) if len(candidates) == 1 else (10.0, 11.0)

    result = run_llamea(
        4,
        LLaMEAConfig(iterations=1),
        generate=lambda _candidate, _iteration: 3,
        evaluate_cohort=evaluate_cohort,
    )
    assert result.accepted == (False,)
    assert result.scores == (10.0, 10.0)


def test_llamea_rejects_invalid_budget():
    with pytest.raises(ValueError, match="positive"):
        LLaMEAConfig(iterations=0)

    with pytest.raises(ValueError, match="integer"):
        LLaMEAConfig(iterations=True)
    with pytest.raises(ValueError, match="boolean"):
        LLaMEAConfig(accept_equal=1)


def test_llamea_result_rejects_incomplete_trace():
    from mohh.search.llamea.search import LLaMEAResult

    with pytest.raises(ValueError, match="proposal trace"):
        LLaMEAResult("candidate", 1.0, (1.0, 1.0), (True,), 1)


def test_llamea_result_rejects_inconsistent_incumbent_score():
    from mohh.search.llamea.search import LLaMEAResult

    with pytest.raises(ValueError, match="match the final score"):
        LLaMEAResult(
            "candidate",
            2.0,
            (1.0, 1.0),
            (False,),
            1,
            proposals=("candidate",),
        )


def test_llamea_result_rejects_malformed_trace_types():
    from mohh.search.llamea.search import LLaMEAResult

    with pytest.raises(ValueError, match="acceptance trace"):
        LLaMEAResult("candidate", 1.0, (1.0, 1.0), (1,), 1, proposals=("next",))
    with pytest.raises(ValueError, match="feedback trace"):
        LLaMEAResult(
            "candidate",
            1.0,
            (1.0, 1.0),
            (False,),
            1,
            feedback=(object(),),
            proposals=("next",),
        )


def test_llamea_rejects_non_finite_scores():
    with pytest.raises(ValueError, match="finite"):
        run_llamea(
            1,
            LLaMEAConfig(),
            generate=lambda *_: 2,
            evaluate_cohort=lambda _candidates: (float("nan"),),
        )

    with pytest.raises(ValueError, match="finite numeric score"):
        run_llamea(
            1,
            LLaMEAConfig(),
            generate=lambda *_: 2,
            evaluate_cohort=lambda _candidates: ("bad",),
        )

    with pytest.raises(ValueError, match="numeric score"):
        run_llamea(
            1,
            LLaMEAConfig(),
            generate=lambda *_: 2,
            evaluate_cohort=lambda _candidates: ("1",),
        )


def test_llamea_rejects_cohort_with_wrong_number_of_scores():
    with pytest.raises(ValueError, match="one score per candidate"):
        run_llamea(
            1,
            LLaMEAConfig(),
            generate=lambda *_: 2,
            evaluate_cohort=lambda _candidates: (1.0,),
        )


def test_llamea_rejects_invalid_feedback_artifact():
    with pytest.raises(ValueError, match="FeedbackArtifact"):
        run_llamea(
            1,
            LLaMEAConfig(),
            generate=lambda *_: 2,
            evaluate_cohort=lambda candidates: tuple(map(float, candidates)),
            feedback_factory=lambda *_: None,
        )


def test_llamea_records_feedback_without_changing_evaluation():
    observed = []
    result = run_llamea(
        2,
        LLaMEAConfig(iterations=2),
        generate=lambda candidate, _iteration: candidate - 1,
        evaluate_cohort=lambda candidates: tuple(map(float, candidates)),
        feedback_factory=lambda candidate, score, iteration: FeedbackArtifact(
            "ranking", f"context-{iteration}", {str(candidate): score}
        ),
        generate_with_feedback=lambda candidate, _iteration, artifact: (
            observed.append(artifact) or candidate - 1
        ),
    )
    assert result.incumbent == 0
    assert tuple(item.context_id for item in result.feedback) == (
        "context-0",
        "context-1",
    )
    assert observed == list(result.feedback)


def test_llamea_runs_with_provider_feedback_adapter():
    provider = MockProvider(LlmResponse("2", "mock"))
    generator = LlmProposalGenerator(
        provider,
        "mock",
        render=lambda candidate: str(candidate),
        render_feedback=lambda candidate, feedback: (
            f"{candidate}:{feedback.context_id}"
        ),
        parse=int,
    )
    result = run_llamea(
        1,
        LLaMEAConfig(),
        generate=generator,
        generate_with_feedback=generator.generate_with_feedback,
        feedback_factory=lambda _candidate, _score, _iteration: FeedbackArtifact(
            "ranking", "ctx-1", {"1": 1.0}
        ),
        evaluate_cohort=lambda candidates: tuple(map(float, candidates)),
    )
    assert result.incumbent == 1
    assert result.feedback[0].context_id == "ctx-1"
    assert provider.request_records[0].prompt_sha256


def test_provider_validates_generated_source_before_parsing():
    provider = MockProvider(LlmResponse("import os\ndef op(x):\n    return x", "mock"))
    generator = LlmProposalGenerator(
        provider,
        "mock",
        render=lambda candidate: str(candidate),
        parse=lambda text: text,
        validate=validate_source,
    )
    with pytest.raises(ValueError, match="import"):
        generator("candidate", 0)
