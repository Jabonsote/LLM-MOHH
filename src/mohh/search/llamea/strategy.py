"""Reproducible create/refine proposal selection and provenance."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, TypeVar

Candidate = TypeVar("Candidate")
ProposalStrategy = Literal["create", "refine"]


@dataclass(frozen=True)
class ProposalStrategyContext:
    iteration: int
    strategy: ProposalStrategy
    prompt_source_candidate_id: str | None
    prompt_source_fingerprint: str | None
    compared_incumbent_id: str
    compared_incumbent_fingerprint: str
    targeting_family: str | None = None

    def __post_init__(self) -> None:
        if type(self.iteration) is not int or self.iteration < 0:
            raise ValueError("proposal strategy iteration must be non-negative")
        if self.strategy not in ("create", "refine"):
            raise ValueError("proposal strategy must be create or refine")
        if (
            not isinstance(self.compared_incumbent_id, str)
            or not self.compared_incumbent_id.strip()
            or not isinstance(self.compared_incumbent_fingerprint, str)
            or not self.compared_incumbent_fingerprint.strip()
        ):
            raise ValueError("compared incumbent identity and fingerprint are required")
        if self.strategy == "create" and (
            self.prompt_source_candidate_id is not None
            or self.prompt_source_fingerprint is not None
        ):
            raise ValueError("create strategy cannot include a prompt source")
        if self.strategy == "refine" and (
            not isinstance(self.prompt_source_candidate_id, str)
            or not self.prompt_source_candidate_id.strip()
            or not isinstance(self.prompt_source_fingerprint, str)
            or not self.prompt_source_fingerprint.strip()
        ):
            raise ValueError("refine strategy requires a prompt source")

    def to_payload(self) -> dict[str, object]:
        return {
            "iteration": self.iteration,
            "strategy": self.strategy,
            "prompt_source_candidate_id": self.prompt_source_candidate_id,
            "prompt_source_fingerprint": self.prompt_source_fingerprint,
            "compared_incumbent_id": self.compared_incumbent_id,
            "compared_incumbent_fingerprint": self.compared_incumbent_fingerprint,
            "targeting_family": self.targeting_family,
        }


def choose_proposal_strategy(
    seed: int, iteration: int, decay: float = 0.0, horizon: int = 0
) -> ProposalStrategy:
    """Choose create or refine; ``decay`` fades exploration over the horizon.

    ``decay = 0`` keeps the historical 50/50 choice. With ``decay > 0`` the
    probability of ``create`` shrinks linearly with the remaining budget, as in
    MCTS-AHD (``lambda = lambda0 * (T - t) / T``).
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("proposal strategy seed must be non-negative")
    if type(iteration) is not int or iteration < 0:
        raise ValueError("proposal strategy iteration must be non-negative")
    if isinstance(decay, bool) or not isinstance(decay, (int, float)):
        raise ValueError("exploration decay must be a number")
    if not 0.0 <= float(decay) <= 1.0:
        raise ValueError("exploration decay must be between zero and one")
    if type(horizon) is not int or horizon < 0:
        raise ValueError("exploration horizon must be a non-negative integer")
    digest = sha256(f"llamea-create-refine-v1:{seed}:{iteration}".encode()).digest()
    create = digest[0] & 1 == 1
    if decay and horizon:
        exploration = (
            0.5 * (1.0 - float(decay))
            + 0.5 * float(decay) * (horizon - min(iteration, horizon)) / horizon
        )
        threshold = int(exploration * (2**32))
        create = int.from_bytes(digest[:4], "big") < threshold
    return "create" if create else "refine"


def build_proposal_context(
    seed: int,
    iteration: int,
    incumbent_id: str,
    incumbent: Candidate,
    fingerprint: Callable[[Candidate], str],
    family_history: tuple[str, ...] = (),
    decay: float = 0.0,
    horizon: int = 0,
) -> ProposalStrategyContext:
    from mohh.search.llamea.diversity import (
        least_used_family,
        repeated_incumbent,
    )

    incumbent_fingerprint = fingerprint(incumbent)
    if not isinstance(incumbent_fingerprint, str) or not incumbent_fingerprint.strip():
        raise ValueError("candidate fingerprint must be a nonempty string")
    if not isinstance(incumbent_id, str) or not incumbent_id.strip():
        raise ValueError("incumbent identity must be a nonempty string")
    strategy = choose_proposal_strategy(seed, iteration, decay, horizon)
    if family_history and repeated_incumbent(family_history):
        strategy = "create"
    source_id = incumbent_id if strategy == "refine" else None
    source_fingerprint = incumbent_fingerprint if strategy == "refine" else None
    targeting = least_used_family(family_history) if family_history else None
    return ProposalStrategyContext(
        iteration,
        strategy,
        source_id,
        source_fingerprint,
        incumbent_id,
        incumbent_fingerprint,
        targeting,
    )
