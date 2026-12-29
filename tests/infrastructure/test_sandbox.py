"""Safety boundary tests for generated code execution."""

import selectors
import subprocess
import sys
import threading

import pytest

from mohh.infrastructure import (
    BubblewrapSandbox,
    RejectingSandbox,
    SandboxPolicy,
    SandboxResult,
    SandboxUnavailable,
    probe_sandbox,
)
from mohh.infrastructure.docker_sandbox import DockerSession
from mohh.infrastructure.sandbox import BubblewrapSession


def test_default_sandbox_rejects_untrusted_source():
    with pytest.raises(SandboxUnavailable, match="not configured"):
        RejectingSandbox().execute("raise SystemExit", SandboxPolicy())


def test_sandbox_preflight_reports_rejecting_backend_as_unavailable():
    result = probe_sandbox(RejectingSandbox(), SandboxPolicy())
    assert result.available is False
    assert result.backend == "RejectingSandbox"
    assert result.diagnostic == "validated sandbox backend is not configured"


def test_sandbox_preflight_runs_only_fixed_probe_and_reports_available():
    class StubSandbox:
        def __init__(self):
            self.sources = []

        def execute(self, source, policy):
            self.sources.append(source)
            return SandboxResult(b"sandbox-ready-v1\n", b"", 0)

    sandbox = StubSandbox()
    result = probe_sandbox(sandbox, SandboxPolicy())

    assert result.available is True
    assert result.backend == "StubSandbox"
    assert sandbox.sources == [
        "def probe():\n    return 'sandbox-ready-v1'\nprint(probe())\n"
    ]


def test_sandbox_preflight_rejects_nonzero_and_malformed_responses():
    class StubSandbox:
        def __init__(self, result):
            self.result = result

        def execute(self, _source, _policy):
            return self.result

    unavailable = probe_sandbox(
        StubSandbox(SandboxResult(b"wrong\n", b"", 0)), SandboxPolicy()
    )
    malformed = probe_sandbox(StubSandbox(object()), SandboxPolicy())
    assert unavailable.available is False
    assert malformed.available is False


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


@pytest.mark.parametrize("session_type", [BubblewrapSession, DockerSession])
@pytest.mark.parametrize("already_exited", [False, True])
def test_session_close_releases_parent_pipe_descriptors(session_type, already_exited):
    command = [
        sys.executable,
        "-c",
        "pass" if already_exited else "import time; time.sleep(30)",
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if already_exited:
        process.wait(timeout=5)

    session = session_type.__new__(session_type)
    session._process = process
    session._selector = selectors.DefaultSelector()
    if session_type is BubblewrapSession:
        session._lock = threading.RLock()

    session.close()

    assert process.poll() is not None
    assert process.stdin is not None and process.stdin.closed
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed
