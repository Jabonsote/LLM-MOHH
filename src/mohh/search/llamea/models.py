"""Validated configuration and result contracts for LLaMEA search."""

from dataclasses import dataclass
from typing import Generic

from mohh.moea.profile import LLM_ITERATIONS
from mohh.ranking.models import RankingSnapshot
from mohh.search.llamea.contracts import Candidate, validated_score
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.state import LLaMEASearchState, ProposalGenerationFailure


@dataclass(frozen=True)
class LLaMEAConfig:
    """Validated LLaMEA search settings; optional mechanisms are off at zero."""

    iterations: int = LLM_ITERATIONS
    accept_equal: bool = False
    generation_retries: int | None = 0
    workers: int = 0
    diversity: bool = False
    family_targeting: bool = False
    operator_memory: int = 0
    patience: int = 0
    prior_every: int = 0
    exploration_decay: float = 0.0
    novelty_threshold: float = 0.0
    operator_ucb: bool = False
    reference_in_ranking: bool = False
    prompt_template: str = "cluster"
    variation_prompts: str = "baseline"
    prompt_rank_spread: bool = False
    operator_policy: str = "cluster"
    prompt_history: int = 0
    summary_every: int = 0
    evaluation_retries: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int):
            raise ValueError("iterations must be an integer")
        if self.iterations < 1:
            raise ValueError("iterations must be positive")
        if type(self.accept_equal) is not bool:
            raise ValueError("accept_equal must be a boolean")
        if self.generation_retries is not None and (
            type(self.generation_retries) is not int or self.generation_retries < 0
        ):
            raise ValueError("generation retries must be a non-negative integer")
        if self.evaluation_retries is not None and (
            type(self.evaluation_retries) is not int or self.evaluation_retries < 0
        ):
            raise ValueError(
                "evaluation retries must be a non-negative integer or null"
            )
        if type(self.workers) is not int or self.workers < 0:
            raise ValueError("workers must be a non-negative integer")
        if type(self.diversity) is not bool:
            raise ValueError("diversity must be a boolean")
        if type(self.family_targeting) is not bool:
            raise ValueError("family targeting must be a boolean")
        if type(self.prompt_rank_spread) is not bool:
            raise ValueError("prompt rank spread must be a boolean")
        _validate_options(self)


def _validate_options(config: LLaMEAConfig) -> None:
    """Validate the optional search mechanisms with neutral defaults."""
    for name in (
        "operator_memory",
        "patience",
        "prior_every",
        "prompt_history",
        "summary_every",
    ):
        value = getattr(config, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    for name in ("exploration_decay", "novelty_threshold"):
        value = getattr(config, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"{name} must be between zero and one")
    if type(config.operator_ucb) is not bool:
        raise ValueError("operator UCB must be a boolean")
    if type(config.reference_in_ranking) is not bool:
        raise ValueError("reference_in_ranking must be a boolean")
    if (
        not isinstance(config.prompt_template, str)
        or not config.prompt_template.strip()
    ):
        raise ValueError("prompt_template must be a nonempty string")
    if (
        not isinstance(config.operator_policy, str)
        or not config.operator_policy.strip()
    ):
        raise ValueError("operator_policy must be a nonempty string")
    if config.variation_prompts not in ("baseline", "simplify_perturb"):
        raise ValueError("variation_prompts must be baseline or simplify_perturb")


@dataclass(frozen=True)
class LLaMEAResult(Generic[Candidate]):
    """Immutable outcome of a LLaMEA run; trace lengths and identities are validated."""

    incumbent: Candidate
    incumbent_score: float
    scores: tuple[float, ...]
    accepted: tuple[bool, ...]
    iterations: int
    feedback: tuple[FeedbackArtifact, ...] = ()
    proposals: tuple[Candidate, ...] = ()
    incumbent_id: str = "llamea:initial"
    target_iterations: int | None = None
    checkpoint_state: LLaMEASearchState[Candidate] | None = None
    generation_failures: tuple[ProposalGenerationFailure, ...] = ()
    historical_selection_ranking: RankingSnapshot | None = None
    historical_selection_candidates: tuple[tuple[str, Candidate], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int):
            raise ValueError("result iterations must be an integer")
        if self.iterations < 1:
            raise ValueError("result iterations must be positive")
        if self.target_iterations is not None and (
            type(self.target_iterations) is not int
            or self.target_iterations < self.iterations
        ):
            raise ValueError("result target budget is invalid")
        _validate_result_traces(self)
        validated_score(self.incumbent_score, "result incumbent score")
        if not isinstance(self.incumbent_id, str) or not self.incumbent_id.strip():
            raise ValueError("result incumbent identity must be nonempty")
        for score in self.scores:
            validated_score(score, "result scores")
        if self.incumbent_score != self.scores[-1]:
            raise ValueError("result incumbent score must match the final score")
        if self.checkpoint_state is not None and (
            self.checkpoint_state.completed_iterations != self.iterations
            or self.checkpoint_state.incumbent_id != self.incumbent_id
        ):
            raise ValueError("result checkpoint does not match the search result")

    @property
    def budget_complete(self) -> bool:
        """Whether this result reached its configured iteration budget."""
        target = self.target_iterations or self.iterations
        return self.iterations == target

    @classmethod
    def from_state(
        cls, state: LLaMEASearchState[Candidate], target_iterations: int
    ) -> "LLaMEAResult[Candidate]":
        """Build a result from a state at a completed iteration boundary."""
        return cls(
            state.incumbent,
            state.incumbent_score,
            tuple(state.scores),
            tuple(state.accepted),
            state.completed_iterations,
            tuple(state.feedback),
            tuple(state.proposals),
            state.incumbent_id,
            target_iterations,
            state,
            state.generation_failures,
        )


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
