"""Checkpoint codec for the LLM proposal generator."""

from __future__ import annotations

from collections.abc import Mapping

from mohh.infrastructure.llm_contract_validation import Parameter
from mohh.search.llamea.strategy import ProposalStrategyContext

SCHEMA = "llm-proposal-generator-3"
_LEGACY_KEYS = {
    "schema",
    "configuration_id",
    "model",
    "request_id_prefix",
    "max_requests",
    "parameters",
    "ordinal",
    "provider_state",
}


def snapshot_generator_state(
    provider: object,
    *,
    configuration_id: str,
    model: str,
    request_id_prefix: str,
    max_requests: int | None,
    parameters: tuple[Parameter, ...],
    ordinal: int,
    proposal_contexts: tuple[ProposalStrategyContext, ...],
) -> dict[str, object]:
    """Serialize request sequencing and any provider-owned checkpoint state."""
    snapshot = getattr(provider, "snapshot_state", None)
    provider_state = snapshot() if callable(snapshot) else None
    if provider_state is not None and not isinstance(provider_state, Mapping):
        raise ValueError("LLM provider checkpoint must be an object")
    return {
        "schema": SCHEMA,
        "configuration_id": configuration_id,
        "model": model,
        "request_id_prefix": request_id_prefix,
        "max_requests": max_requests,
        "parameters": parameters,
        "ordinal": ordinal,
        "provider_state": provider_state,
        "proposal_contexts": tuple(
            context.to_payload() for context in proposal_contexts
        ),
    }


def restore_generator_state(
    state: Mapping[str, object],
    provider: object,
    *,
    configuration_id: str | None,
    model: str,
    request_id_prefix: str,
    max_requests: int | None,
    parameters: tuple[Parameter, ...],
) -> tuple[int, tuple[ProposalStrategyContext, ...]]:
    """Validate a checkpoint and restore provider state only when it matches."""
    if set(state) not in (_LEGACY_KEYS, _LEGACY_KEYS | {"proposal_contexts"}):
        raise ValueError("LLM generator checkpoint has an invalid structure")
    ordinal = state.get("ordinal")
    provider_state = state.get("provider_state")
    schema = state.get("schema")
    contexts = read_contexts(state.get("proposal_contexts", ()))
    if (
        schema not in ("llm-proposal-generator-2", SCHEMA)
        or (schema == "llm-proposal-generator-2" and "proposal_contexts" in state)
        or (schema == SCHEMA and "proposal_contexts" not in state)
        or configuration_id is None
        or state.get("configuration_id") != configuration_id
        or state.get("model") != model
        or state.get("request_id_prefix") != request_id_prefix
        or state.get("max_requests") != max_requests
        or state.get("parameters") != parameters
        or type(ordinal) is not int
        or ordinal < 0
        or (max_requests is not None and ordinal > max_requests)
        or (provider_state is not None and not isinstance(provider_state, Mapping))
    ):
        raise ValueError("LLM generator checkpoint does not match configuration")
    restore = getattr(provider, "restore_state", None)
    snapshot = getattr(provider, "snapshot_state", None)
    if provider_state is not None:
        if not callable(restore):
            raise ValueError("LLM provider cannot restore checkpoint state")
        restore(provider_state)
    elif callable(snapshot):
        raise ValueError("LLM checkpoint is missing provider state")
    return ordinal, contexts


def record_context(
    contexts: tuple[ProposalStrategyContext, ...],
    context: ProposalStrategyContext,
) -> tuple[ProposalStrategyContext, ...]:
    """Append one contiguous strategy context, tolerating an identical retry."""
    if contexts:
        previous = contexts[-1]
        if context.iteration == previous.iteration:
            if context != previous:
                raise ValueError("proposal retry changed its strategy context")
            return contexts
        if context.iteration != previous.iteration + 1:
            raise ValueError("proposal strategy history is not contiguous")
    elif context.iteration != 0:
        raise ValueError("proposal strategy history must start at iteration zero")
    return (*contexts, context)


def read_contexts(value: object) -> tuple[ProposalStrategyContext, ...]:
    """Decode persisted proposal contexts and require a contiguous sequence."""
    if not isinstance(value, (tuple, list)):
        raise ValueError("LLM generator proposal contexts must be a sequence")
    contexts: list[ProposalStrategyContext] = []
    for item in value:
        if not isinstance(item, Mapping) or set(item) != {
            "iteration",
            "strategy",
            "prompt_source_candidate_id",
            "prompt_source_fingerprint",
            "compared_incumbent_id",
            "compared_incumbent_fingerprint",
        }:
            raise ValueError("LLM generator proposal context is invalid")
        strategy = item["strategy"]
        if strategy not in ("create", "refine"):
            raise ValueError("LLM generator proposal strategy is invalid")
        contexts.append(
            ProposalStrategyContext(
                item["iteration"],
                strategy,
                item["prompt_source_candidate_id"],
                item["prompt_source_fingerprint"],
                item["compared_incumbent_id"],
                item["compared_incumbent_fingerprint"],
            )
        )
    if any(item.iteration != index for index, item in enumerate(contexts)):
        raise ValueError("LLM generator proposal contexts are not contiguous")
    return tuple(contexts)
