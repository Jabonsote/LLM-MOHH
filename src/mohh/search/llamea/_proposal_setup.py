"""Setup validation for LLM proposal generators."""

from mohh.infrastructure.llm_contract_validation import Parameter, validate_parameters


def validate_generator_setup(
    model: str,
    request_id_prefix: str,
    max_requests: int | None,
    configuration_id: str | None,
    parameters: tuple[Parameter, ...],
) -> None:
    """Reject invalid generator configuration before any provider is stored."""
    if not model:
        raise ValueError("model is required")
    if not request_id_prefix:
        raise ValueError("request id prefix is required")
    if max_requests is not None and (
        type(max_requests) is not int or max_requests < 1
    ):
        raise ValueError("max requests must be a positive integer")
    if configuration_id is not None and (
        not isinstance(configuration_id, str) or not configuration_id.strip()
    ):
        raise ValueError("configuration identity must be a nonempty string")
    if not isinstance(parameters, tuple):
        raise ValueError("LLM generation parameters must be a tuple")
    validate_parameters(parameters)
