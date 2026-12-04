"""Provider-independent error and token usage records."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LlmError:
    """A provider or protocol error without credentials or private data."""

    code: str
    message: str
    retryable: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError("LLM error code is required")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("LLM error message is required")
        if self.retryable is not None and not isinstance(self.retryable, bool):
            raise ValueError("LLM error retryable flag must be boolean")


@dataclass(frozen=True)
class TokenUsage:
    """Token counters; ``None`` means that the provider did not report them."""

    input_tokens: int | None = None
    output_tokens: int | None = None

    def __post_init__(self) -> None:
        for value in (self.input_tokens, self.output_tokens):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError("token counts must be non-negative integers")
