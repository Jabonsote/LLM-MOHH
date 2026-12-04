"""Explicit boundary for executing untrusted generated operators."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SandboxPolicy:
    network: bool = False
    max_seconds: float = 1.0
    max_output_bytes: int = 1_000_000

    def __post_init__(self) -> None:
        if self.network or self.max_seconds <= 0 or self.max_output_bytes < 1:
            raise ValueError("sandbox policy must deny network and use positive limits")


class SandboxExecutor(Protocol):
    def execute(self, source: str, policy: SandboxPolicy) -> object: ...


class SandboxUnavailable(RuntimeError):
    """Raised when no validated isolation backend has been configured."""


class RejectingSandbox:
    """Safe default that never evaluates generated source in-process."""

    def execute(self, source: str, policy: SandboxPolicy) -> object:
        del source, policy
        raise SandboxUnavailable("validated sandbox backend is not configured")
