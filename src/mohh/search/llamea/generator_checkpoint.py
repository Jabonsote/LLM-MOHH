"""Checkpoint codec for the LLM proposal generator."""

from __future__ import annotations

from collections.abc import Mapping

from mohh.infrastructure.llm_contract_validation import Parameter
from mohh.search.llamea._generator_context_codec import read_contexts, record_context
from mohh.search.llamea._generator_restore_validation import (
    SCHEMA,
    validate_checkpoint_identity,
)
from mohh.search.llamea.strategy import ProposalStrategyContext

__all__ = [
    "SCHEMA",
    "read_contexts",
    "record_context",
    "restore_generator_state",
    "snapshot_generator_state",
]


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
    provider_state = _provider_snapshot(provider)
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
    ordinal = validate_checkpoint_identity(
        state, configuration_id, model, request_id_prefix, max_requests, parameters
    )
    contexts = read_contexts(state.get("proposal_contexts", ()))
    _restore_provider_state(provider, state.get("provider_state"))
    return ordinal, contexts


def _provider_snapshot(provider: object) -> Mapping[str, object] | None:
    snapshot = getattr(provider, "snapshot_state", None)
    provider_state = snapshot() if callable(snapshot) else None
    if provider_state is not None and not isinstance(provider_state, Mapping):
        raise ValueError("LLM provider checkpoint must be an object")
    return provider_state


def _restore_provider_state(provider: object, provider_state: object) -> None:
    restore = getattr(provider, "restore_state", None)
    snapshot = getattr(provider, "snapshot_state", None)
    if provider_state is not None:
        if not callable(restore):
            raise ValueError("LLM provider cannot restore checkpoint state")
        if not isinstance(provider_state, Mapping):
            raise ValueError("LLM generator checkpoint does not match configuration")
        restore(provider_state)
    elif callable(snapshot):
        raise ValueError("LLM checkpoint is missing provider state")
