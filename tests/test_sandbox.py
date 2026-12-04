"""Safety boundary tests for generated code execution."""

import pytest

from mohh.infrastructure import RejectingSandbox, SandboxPolicy, SandboxUnavailable


def test_default_sandbox_rejects_untrusted_source():
    with pytest.raises(SandboxUnavailable, match="not configured"):
        RejectingSandbox().execute("raise SystemExit", SandboxPolicy())


def test_sandbox_policy_denies_network():
    with pytest.raises(ValueError, match="deny network"):
        SandboxPolicy(network=True)
