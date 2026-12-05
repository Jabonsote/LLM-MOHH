"""Safety boundary tests for generated code execution."""

import subprocess

import pytest

from mohh.infrastructure import (
    BubblewrapSandbox,
    RejectingSandbox,
    SandboxPolicy,
    SandboxUnavailable,
)


def test_default_sandbox_rejects_untrusted_source():
    with pytest.raises(SandboxUnavailable, match="not configured"):
        RejectingSandbox().execute("raise SystemExit", SandboxPolicy())


@pytest.mark.parametrize(
    ("source", "policy"),
    [(b"print(1)", SandboxPolicy()), ("print(1)", object())],
)
def test_sandbox_rejects_invalid_execution_inputs(source, policy):
    with pytest.raises(TypeError, match="sandbox"):
        RejectingSandbox().execute(source, policy)


def test_sandbox_policy_denies_network():
    with pytest.raises(ValueError, match="deny network"):
        SandboxPolicy(network=True)


@pytest.mark.parametrize(
    "field",
    ["max_seconds", "max_output_bytes", "max_memory_bytes"],
)
def test_sandbox_policy_requires_positive_limits(field):
    values = {field: 0}
    with pytest.raises(ValueError, match="positive limits"):
        SandboxPolicy(**values)


@pytest.mark.parametrize(
    "values",
    [
        {"network": 1},
        {"max_seconds": "1"},
        {"max_seconds": float("nan")},
        {"max_seconds": float("inf")},
        {"max_output_bytes": True},
    ],
)
def test_sandbox_policy_rejects_invalid_types(values):
    with pytest.raises(ValueError, match="positive limits"):
        SandboxPolicy(**values)


def test_bubblewrap_sandbox_executes_validated_source_when_available():
    try:
        sandbox = BubblewrapSandbox()
    except SandboxUnavailable:
        pytest.skip("bubblewrap unavailable")
    try:
        result = sandbox.execute(
            "def operator(x):\n    return x\nprint('ok')", SandboxPolicy()
        )
    except SandboxUnavailable:
        pytest.skip("bubblewrap namespaces unavailable")
    assert result.stdout == b"ok\n"
    assert result.returncode == 0


def test_bubblewrap_sandbox_rejects_imports_before_execution():
    try:
        sandbox = BubblewrapSandbox()
    except SandboxUnavailable:
        pytest.skip("bubblewrap unavailable")
    with pytest.raises(ValueError, match="import"):
        sandbox.execute("import os\ndef operator(x):\n    return x", SandboxPolicy())


def test_sandbox_bounds_captured_output_before_reading_it(monkeypatch):
    import mohh.infrastructure.sandbox as sandbox_module

    sandbox = BubblewrapSandbox.__new__(BubblewrapSandbox)
    sandbox._executable = "/usr/bin/bwrap"

    def emit_excess_output(command, *, stdout, stderr, **_kwargs):
        stdout.write(b"x" * 17)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(sandbox_module.subprocess, "run", emit_excess_output)
    with pytest.raises(SandboxUnavailable, match="output limit"):
        sandbox.execute(
            "def operator(x):\n    return x\n",
            SandboxPolicy(max_output_bytes=16),
        )


def test_child_limits_output_file_size(monkeypatch):
    import mohh.infrastructure.sandbox as sandbox_module

    limits = []
    monkeypatch.setattr(
        sandbox_module,
        "setrlimit",
        lambda resource, values: limits.append((resource, values)),
    )
    sandbox_module._set_limits(SandboxPolicy(max_output_bytes=64))
    assert sandbox_module.RLIMIT_FSIZE in {resource for resource, _ in limits}
    assert limits[-1][1] == (64, 64)
