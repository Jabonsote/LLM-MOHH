"""Provider-independent error and resource usage records."""

import math
from dataclasses import dataclass
from typing import Literal

CostBasis = Literal["provider_reported", "estimated", "invoiced"]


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


@dataclass(frozen=True)
class CostUsage:
    """Cost amount with explicit currency and source basis."""

    amount: float
    currency: str
    basis: CostBasis

    def __post_init__(self) -> None:
        if (
            isinstance(self.amount, bool)
            or not isinstance(self.amount, (int, float))
            or not math.isfinite(self.amount)
            or self.amount < 0
        ):
            raise ValueError("LLM cost must be finite and non-negative")
        if not isinstance(self.currency, str):
            raise ValueError("LLM cost currency must be a three-letter code")
        normalized = self.currency.strip().upper()
        if len(normalized) != 3 or any(not "A" <= char <= "Z" for char in normalized):
            raise ValueError("LLM cost currency must be a three-letter code")
        object.__setattr__(self, "currency", normalized)
        if self.basis not in ("provider_reported", "estimated", "invoiced"):
            raise ValueError("LLM cost basis is unsupported")
