"""Reproducible create/refine proposal selection and provenance."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, TypeVar

Candidate = TypeVar("Candidate")
ProposalStrategy = Literal["create", "refine", "refine_prior", "combine"]


@dataclass(frozen=True)
class ProposalStrategyContext:
    """Auditable record of how one proposal was steered and from what.

    ``combine`` supplies both prior and incumbent. ``refine`` uses one source
    identified by ``prompt_source_candidate_id`` and
    ``prompt_source_fingerprint``. ``compared_incumbent_id`` and
    ``compared_incumbent_fingerprint`` always identify the incumbent the
    proposal will be scored against. ``targeting_family`` records the operator
    family the prompt asked for, and ``prior_source`` indexes the prior
    candidate reused as source when refinement is driven by priors.

    Inconsistent combinations, such as a create strategy carrying a prompt
    source or a refine strategy without one, raise ``ValueError``.
    """

    iteration: int
    strategy: ProposalStrategy
    prompt_source_candidate_id: str | None
    prompt_source_fingerprint: str | None
    compared_incumbent_id: str
    compared_incumbent_fingerprint: str
    targeting_family: str | None = None
    prior_source: int | None = None

    def __post_init__(self) -> None:
        if type(self.iteration) is not int or self.iteration < 0:
            raise ValueError("proposal strategy iteration must be non-negative")
        if self.strategy not in ("create", "refine", "refine_prior", "combine"):
            raise ValueError("proposal strategy must be create or refine or combine")
        if self.prior_source is not None and (
            type(self.prior_source) is not int
            or self.prior_source < 0
            or self.strategy == "create"
        ):
            raise ValueError("invalid prior index")
        if self.strategy in ("combine", "refine_prior") and self.prior_source is None:
            raise ValueError("prior strategy requires a prior")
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
        if self.strategy != "create" and (
            not isinstance(self.prompt_source_candidate_id, str)
            or not self.prompt_source_candidate_id.strip()
            or not isinstance(self.prompt_source_fingerprint, str)
            or not self.prompt_source_fingerprint.strip()
        ):
            raise ValueError("refine strategy requires a prompt source")

    def to_payload(self) -> dict[str, object]:
        """Serialize the context into the checkpoint-friendly payload shape.

        The keys must stay in sync with the decoder in
        ``_generator_context_codec``, which rejects payloads with missing or
        unexpected fields.
        """
        return {
            "iteration": self.iteration,
            "strategy": self.strategy,
            "prompt_source_candidate_id": self.prompt_source_candidate_id,
            "prompt_source_fingerprint": self.prompt_source_fingerprint,
            "compared_incumbent_id": self.compared_incumbent_id,
            "compared_incumbent_fingerprint": self.compared_incumbent_fingerprint,
            "targeting_family": self.targeting_family,
            "prior_source": self.prior_source,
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
    prior_every: int = 0,
    prior_candidates: tuple[tuple[str, str], ...] = (),
    operator_policy: str | None = None,
    prior_usage: Mapping[int, int] | None = None,
    family_targeting: bool = False,
) -> ProposalStrategyContext:
    """Decide the create/refine strategy for one iteration and record its lineage.

    The base choice comes from ``choose_proposal_strategy`` and is forced to
    ``create`` when the recent family history keeps repeating the same target.
    Two mechanisms can then redirect the prompt source to a prior candidate:
    periodic refinement every ``prior_every`` iterations, and the ``cluster``
    operator policy when it draws ``combine`` with at least two priors.
    Combination includes the incumbent as a second source.

    The result depends only on the seed, the iteration and the passed history,
    so replays reproduce identical contexts. A blank incumbent identity or a
    fingerprint that is not a nonempty string raises ``ValueError``.
    """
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
    policy = None
    if operator_policy is not None:
        from mohh.search.llamea.operator_policy import resolve_policy

        policy = resolve_policy(operator_policy)
    if family_targeting and family_history and repeated_incumbent(family_history):
        strategy = "create"
    source_id = incumbent_id if strategy == "refine" else None
    source_fingerprint = incumbent_fingerprint if strategy == "refine" else None
    targeting = None
    prior_source: int | None = None
    if (
        prior_candidates
        and prior_every > 0
        and iteration > 0
        and iteration % prior_every == 0
    ):
        prior_source = (iteration // prior_every - 1) % len(prior_candidates)
        source_id, source_fingerprint = prior_candidates[prior_source]
        strategy = "refine_prior"
    elif policy is not None and len(prior_candidates) >= 2:
        if policy.choose(seed, iteration, True) == "combine":
            eligible = [
                i
                for i, (_, digest) in enumerate(prior_candidates)
                if digest != incumbent_fingerprint
            ]
            if eligible:
                usage = prior_usage or {}
                prior_source = min(eligible, key=lambda i: usage.get(i, 0))
                source_id, source_fingerprint = prior_candidates[prior_source]
                strategy = "combine"
    if family_targeting and strategy == "create":
        targeting = least_used_family(family_history)
    return ProposalStrategyContext(
        iteration,
        strategy,
        source_id,
        source_fingerprint,
        incumbent_id,
        incumbent_fingerprint,
        targeting,
        prior_source,
    )
