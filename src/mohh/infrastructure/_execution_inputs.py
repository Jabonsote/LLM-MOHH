"""Shared input validation for isolated execution backends."""

from mohh.infrastructure._sandbox_policy import SandboxPolicy


def validate_execution_inputs(source: str, policy: SandboxPolicy) -> None:
    """Reject non-text payloads and non-policy execution requests."""
    if not isinstance(source, str):
        raise TypeError("sandbox source must be text")
    if not isinstance(policy, SandboxPolicy):
        raise TypeError("sandbox policy must be a SandboxPolicy")
