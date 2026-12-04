"""Small deterministic (1+1) search core with injected generation and scoring."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from mohh.search.llamea.feedback import FeedbackArtifact, build_feedback

Candidate = TypeVar("Candidate")
Generate = Callable[[Candidate, int], Candidate]
GenerateWithFeedback = Callable[[Candidate, int, FeedbackArtifact], Candidate]
EvaluateCohort = Callable[[tuple[Candidate, ...]], tuple[float, ...]]
FeedbackFactory = Callable[[Candidate, float, int], FeedbackArtifact]


@dataclass(frozen=True)
class LLaMEAConfig:
    iterations: int = 1
    accept_equal: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int):
            raise ValueError("iterations must be an integer")
        if self.iterations < 1:
            raise ValueError("iterations must be positive")
        if type(self.accept_equal) is not bool:
            raise ValueError("accept_equal must be a boolean")


@dataclass(frozen=True)
class LLaMEAResult(Generic[Candidate]):
    incumbent: Candidate
    incumbent_score: float
    scores: tuple[float, ...]
    accepted: tuple[bool, ...]
    iterations: int
    feedback: tuple[FeedbackArtifact, ...] = ()
    proposals: tuple[Candidate, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int):
            raise ValueError("result iterations must be an integer")
        if self.iterations < 1:
            raise ValueError("result iterations must be positive")
        _validate_result_traces(self)
        _validated_score(self.incumbent_score, "result incumbent score")
        for score in self.scores:
            _validated_score(score, "result scores")
        if self.incumbent_score != self.scores[-1]:
            raise ValueError("result incumbent score must match the final score")


def _validate_result_traces(result: LLaMEAResult[Candidate]) -> None:
    if not isinstance(result.scores, tuple):
        raise ValueError("result scores must be a tuple")
    if not isinstance(result.accepted, tuple) or not all(
        isinstance(value, bool) for value in result.accepted
    ):
        raise ValueError("result acceptance trace must contain booleans")
    if not isinstance(result.proposals, tuple):
        raise ValueError("result proposal trace must be a tuple")
    if not isinstance(result.feedback, tuple) or not all(
        isinstance(value, FeedbackArtifact) for value in result.feedback
    ):
        raise ValueError("result feedback trace must contain artifacts")
    if len(result.scores) != result.iterations + 1:
        raise ValueError("result scores must include the initial score")
    if len(result.accepted) != result.iterations:
        raise ValueError("result acceptance trace is incomplete")
    if len(result.proposals) != result.iterations:
        raise ValueError("result proposal trace is incomplete")
    if result.feedback and len(result.feedback) != result.iterations:
        raise ValueError("result feedback trace is incomplete")


def run_llamea(
    initial: Candidate,
    config: LLaMEAConfig,
    *,
    generate: Generate[Candidate],
    evaluate_cohort: EvaluateCohort[Candidate],
    generate_with_feedback: GenerateWithFeedback[Candidate] | None = None,
    feedback_factory: FeedbackFactory[Candidate] | None = None,
) -> LLaMEAResult[Candidate]:
    """Run one-plus-one minimization without knowing candidate semantics."""
    feedback_factory = _resolve_feedback_factory(
        generate_with_feedback, feedback_factory
    )
    incumbent = initial
    score = _score_cohort((incumbent,), evaluate_cohort)[0]
    scores: list[float] = [score]
    accepted: list[bool] = []
    feedback_records: list[FeedbackArtifact] = []
    proposals: list[Candidate] = []
    for iteration in range(config.iterations):
        artifact = _create_iteration_feedback(
            feedback_factory, incumbent, score, iteration
        )
        feedback_records.append(artifact)
        proposal = _create_proposal(
            generate, generate_with_feedback, incumbent, iteration, artifact
        )
        current_score, proposal_score = _score_incumbent_and_proposal(
            incumbent, proposal, evaluate_cohort
        )
        current_score = _validated_score(current_score, "current score")
        proposal_score = _validated_score(proposal_score, "proposal score")
        proposals.append(proposal)
        is_better = _is_accepted(proposal_score, current_score, config.accept_equal)
        accepted.append(is_better)
        if is_better:
            incumbent, score = proposal, proposal_score
        else:
            score = current_score
        scores.append(score)
    return LLaMEAResult(
        incumbent,
        score,
        tuple(scores),
        tuple(accepted),
        config.iterations,
        tuple(feedback_records),
        tuple(proposals),
    )


def _resolve_feedback_factory(
    generator: GenerateWithFeedback[Candidate] | None,
    factory: FeedbackFactory[Candidate] | None,
) -> FeedbackFactory[Candidate] | None:
    if generator is None or factory is not None:
        return factory
    return lambda _candidate, _score, _iteration: build_feedback("disabled")


def _create_iteration_feedback(
    factory: FeedbackFactory[Candidate] | None,
    candidate: Candidate,
    score: float,
    iteration: int,
) -> FeedbackArtifact:
    if factory is None:
        return build_feedback("disabled")
    feedback = factory(candidate, score, iteration)
    if not isinstance(feedback, FeedbackArtifact):
        raise ValueError("feedback factory must return a FeedbackArtifact")
    return feedback


def _create_proposal(
    generate: Generate[Candidate],
    generate_with_feedback: GenerateWithFeedback[Candidate] | None,
    incumbent: Candidate,
    iteration: int,
    feedback: FeedbackArtifact,
) -> Candidate:
    if generate_with_feedback is not None:
        return generate_with_feedback(incumbent, iteration, feedback)
    return generate(incumbent, iteration)


def _is_accepted(
    proposal_score: float, current_score: float, accept_equal: bool
) -> bool:
    return proposal_score < current_score or (
        accept_equal and proposal_score == current_score
    )


def _validated_score(score: object, label: str = "LLaMEA evaluator") -> float:
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"{label} must be a finite numeric score")
    value = float(score)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a finite numeric score")
    return value


def _score_incumbent_and_proposal(
    incumbent: Candidate,
    proposal: Candidate,
    evaluate_cohort: EvaluateCohort[Candidate],
) -> tuple[float, float]:
    scores = _score_cohort((incumbent, proposal), evaluate_cohort)
    if len(scores) != 2:
        raise ValueError("cohort evaluator must return one score per candidate")
    return scores[0], scores[1]


def _score_cohort(
    candidates: tuple[Candidate, ...], evaluate: EvaluateCohort[Candidate]
) -> tuple[float, ...]:
    scores = evaluate(candidates)
    if len(scores) != len(candidates):
        raise ValueError("cohort evaluator must return one score per candidate")
    return tuple(_validated_score(score) for score in scores)
