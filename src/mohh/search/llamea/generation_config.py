"""Resolved, serializable configuration for LLM proposal generation."""

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from mohh.core.identity import config_id
from mohh.infrastructure.llm_contract_validation import Parameter, validate_parameters


@dataclass(frozen=True)
class LlmGenerationConfig:
    """Model and request budget settings kept separate from search policy."""

    provider: str
    model: str
    parameters: tuple[Parameter, ...] = ()
    max_requests: int | None = 1
    endpoint: str | None = None
    ledger_path: str | None = None
    temperature_end: float | None = None
    context_window: int | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.provider, str)
            or not self.provider.strip()
            or not isinstance(self.model, str)
            or not self.model.strip()
        ):
            raise ValueError("LLM provider and model are required")
        if self.max_requests is not None and (
            type(self.max_requests) is not int or self.max_requests < 1
        ):
            raise ValueError("LLM request budget must be a positive integer")
        validate_parameters(self.parameters)
        if self.temperature_end is not None:
            start = dict(self.parameters).get("temperature")
            for value in (start, self.temperature_end):
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (float, int))
                    or not 0 <= value <= 2
                ):
                    raise ValueError("schedule requires temperatures in [0, 2]")
        if self.context_window is not None and (
            type(self.context_window) is not int or self.context_window < 1
        ):
            raise ValueError("context_window must be a positive integer")
        if self.endpoint is not None:
            _validate_endpoint(self.endpoint)
        if self.ledger_path is not None and (
            not isinstance(self.ledger_path, str) or not self.ledger_path.strip()
        ):
            raise ValueError("LLM ledger path must be nonempty when provided")

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "LlmGenerationConfig":
        allowed = {
            "provider",
            "model",
            "parameters",
            "max_requests",
            "temperature_end",
            "endpoint",
            "ledger_path",
            "context_window",
        }
        if set(value) - allowed:
            raise ValueError("unknown LLM generation configuration fields")
        raw_parameters = value.get("parameters", {})
        if not isinstance(raw_parameters, dict):
            raise ValueError("LLM parameters must be an object")
        parameters = tuple(sorted(raw_parameters.items()))
        return cls(
            provider=value.get("provider", "vllm"),
            model=value.get("model", ""),
            parameters=parameters,
            max_requests=value.get("max_requests", 1),
            temperature_end=value.get("temperature_end"),
            endpoint=value.get("endpoint"),
            ledger_path=value.get("ledger_path"),
            context_window=value.get("context_window"),
        )

    @property
    def identity(self) -> str:
        value = self.to_mapping()
        value.pop("ledger_path", None)
        return config_id(value)

    def to_mapping(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "parameters": dict(self.parameters),
            "max_requests": self.max_requests,
            "endpoint": self.endpoint,
        }
        if self.temperature_end is not None:
            value["temperature_end"] = self.temperature_end
        if self.ledger_path is not None:
            value["ledger_path"] = self.ledger_path
        if self.context_window is not None:
            value["context_window"] = self.context_window
        return value


def _validate_endpoint(endpoint: str) -> None:
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("LLM endpoint must be nonempty when provided")
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "LLM endpoint must not embed credentials, query parameters, or fragments"
        )
