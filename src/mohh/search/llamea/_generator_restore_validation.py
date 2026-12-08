"""Identity validation for restored LLM generator checkpoints."""

from collections.abc import Mapping

from mohh.infrastructure.llm_contract_validation import Parameter

SCHEMA = "llm-proposal-generator-3"
_LEGACY_SCHEMA = "llm-proposal-generator-2"
_CORE_KEYS = frozenset(
    {
        "schema",
        "configuration_id",
        "model",
        "request_id_prefix",
        "max_requests",
        "parameters",
        "ordinal",
        "provider_state",
    }
)


def validate_checkpoint_identity(
    state: Mapping[str, object],
    configuration_id: str | None,
    model: str,
    request_id_prefix: str,
    max_requests: int | None,
    parameters: tuple[Parameter, ...],
) -> int:
    """Validate schema, configuration identity, and ordinal bounds."""
    if set(state) not in (_CORE_KEYS, _CORE_KEYS | {"proposal_contexts"}):
        raise ValueError("LLM generator checkpoint has an invalid structure")
    schema = state.get("schema")
    if (
        schema not in (_LEGACY_SCHEMA, SCHEMA)
        or (schema == _LEGACY_SCHEMA and "proposal_contexts" in state)
        or (schema == SCHEMA and "proposal_contexts" not in state)
        or configuration_id is None
        or state.get("configuration_id") != configuration_id
        or state.get("model") != model
        or state.get("request_id_prefix") != request_id_prefix
        or state.get("max_requests") != max_requests
        or state.get("parameters") != parameters
    ):
        raise ValueError("LLM generator checkpoint does not match configuration")
    ordinal = state.get("ordinal")
    if (
        type(ordinal) is not int
        or ordinal < 0
        or (max_requests is not None and ordinal > max_requests)
    ):
        raise ValueError("LLM generator checkpoint does not match configuration")
    return ordinal
