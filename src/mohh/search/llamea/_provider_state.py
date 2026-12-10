"""Generator state helpers for checkpointed LLaMEA providers."""

from collections.abc import Mapping

from mohh.infrastructure.llm_contracts import LlmProvider
from mohh.search.llamea._provider_setup import GeneratorSetup
from mohh.search.llamea.generator_checkpoint import (
    restore_generator_state,
    snapshot_generator_state,
)
from mohh.search.llamea.strategy import ProposalStrategyContext


def snapshot_state(
    provider: LlmProvider,
    setup: GeneratorSetup,
    ordinal: int,
    proposal_contexts: tuple[ProposalStrategyContext, ...],
) -> dict[str, object]:
    """Capture resumable state only for a named generation configuration."""
    if setup.configuration_id is None:
        raise ValueError("LLM checkpoint requires an explicit configuration identity")
    return snapshot_generator_state(
        provider,
        configuration_id=setup.configuration_id,
        model=setup.model,
        request_id_prefix=setup.request_id_prefix,
        max_requests=setup.max_requests,
        parameters=setup.parameters,
        ordinal=ordinal,
        proposal_contexts=proposal_contexts,
    )


def restore_state(
    provider: LlmProvider, setup: GeneratorSetup, state: Mapping[str, object]
) -> tuple[int, tuple[ProposalStrategyContext, ...]]:
    """Restore request sequencing only for an identical generator setup."""
    return restore_generator_state(
        state,
        provider,
        configuration_id=setup.configuration_id,
        model=setup.model,
        request_id_prefix=setup.request_id_prefix,
        max_requests=setup.max_requests,
        parameters=setup.parameters,
    )
