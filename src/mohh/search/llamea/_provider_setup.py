"""Validated setup for LLM proposal generators."""

from dataclasses import dataclass

from mohh.infrastructure.llm_contract_validation import Parameter
from mohh.search.llamea._proposal_setup import validate_generator_setup


@dataclass(frozen=True)
class GeneratorSetup:
    """Immutable identity and request limits for one provider-backed generator."""

    model: str
    request_id_prefix: str
    max_requests: int | None
    configuration_id: str | None
    parameters: tuple[Parameter, ...]

    def validate(self) -> None:
        validate_generator_setup(
            self.model,
            self.request_id_prefix,
            self.max_requests,
            self.configuration_id,
            self.parameters,
        )
