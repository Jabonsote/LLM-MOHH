"""Small deterministic (1+1) search core with injected generation and scoring."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from mohh.search.llamea.feedback import FeedbackArtifact, build_feedback

Candidate = TypeVar("Candidate")
Generate = Callable[[Candidate, int], Candidate]
GenerateWithFeedback = Callable[[Candidate, int, FeedbackArtifact], Candidate]
Evaluate = Callable[[Candidate], float]
FeedbackFactory = Callable[[Candidate, float, int], FeedbackArtifact]


@dataclass(frozen=True)
class LLaMEAConfig:
    iterations: int = 1
    accept_equal: bool = False

    def __post_init__(self) -> None:
        if self.iterations < 1:
            raise ValueError("iterations must be positive")


@dataclass(frozen=True)
class LLaMEAResult(Generic[Candidate]):
    incumbent: Candidate
    incumbent_score: float
    scores: tuple[float, ...]
    accepted: tuple[bool, ...]
    iterations: int
    feedback: tuple[FeedbackArtifact, ...] = ()


def run_llamea(
    initial: Candidate,
    config: LLaMEAConfig,
    *,
    generate: Generate[Candidate],
    evaluate: Evaluate[Candidate],
    generate_with_feedback: GenerateWithFeedback[Candidate] | None = None,
    feedback_factory: FeedbackFactory[Candidate] | None = None,
) -> LLaMEAResult[Candidate]:
    """Run one-plus-one minimization without knowing candidate semantics."""
    if generate_with_feedback is not None and feedback_factory is None:

        def disabled_feedback(
            _candidate: Candidate, _score: float, _iteration: int
        ) -> FeedbackArtifact:
            return build_feedback("disabled")

        feedback_factory = disabled_feedback
    incumbent = initial
    score = evaluate(incumbent)
    _validate_score(score)
    scores: list[float] = [score]
    accepted: list[bool] = []
    feedback_records: list[FeedbackArtifact] = []
    for iteration in range(config.iterations):
        artifact = (
            feedback_factory(incumbent, score, iteration)
            if feedback_factory is not None
            else build_feedback("disabled")
        )
        feedback_records.append(artifact)
        proposal = (
            generate_with_feedback(incumbent, iteration, artifact)
            if generate_with_feedback is not None
            else generate(incumbent, iteration)
        )
        proposal_score = evaluate(proposal)
        _validate_score(proposal_score)
        is_better = proposal_score < score or (
            config.accept_equal and proposal_score == score
        )
        accepted.append(is_better)
        if is_better:
            incumbent, score = proposal, proposal_score
        scores.append(score)
    return LLaMEAResult(
        incumbent,
        score,
        tuple(scores),
        tuple(accepted),
        config.iterations,
        tuple(feedback_records),
    )


def _validate_score(score: float) -> None:
    if not math.isfinite(float(score)):
        raise ValueError("LLaMEA evaluator must return a finite score")
