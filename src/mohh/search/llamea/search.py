"""Small deterministic (1+1) search core with injected generation and scoring."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

Candidate = TypeVar("Candidate")
Generate = Callable[[Candidate, int], Candidate]
Evaluate = Callable[[Candidate], float]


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


def run_llamea(
    initial: Candidate,
    config: LLaMEAConfig,
    *,
    generate: Generate[Candidate],
    evaluate: Evaluate[Candidate],
) -> LLaMEAResult[Candidate]:
    """Run one-plus-one minimization without knowing candidate semantics."""
    incumbent = initial
    score = evaluate(incumbent)
    scores: list[float] = [score]
    accepted: list[bool] = []
    for iteration in range(config.iterations):
        proposal = generate(incumbent, iteration)
        proposal_score = evaluate(proposal)
        is_better = proposal_score < score or (
            config.accept_equal and proposal_score == score
        )
        accepted.append(is_better)
        if is_better:
            incumbent, score = proposal, proposal_score
        scores.append(score)
    return LLaMEAResult(
        incumbent, score, tuple(scores), tuple(accepted), config.iterations
    )
