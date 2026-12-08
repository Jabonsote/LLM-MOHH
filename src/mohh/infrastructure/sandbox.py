"""Explicit boundaries for executing untrusted generated operators."""

import shutil
import subprocess
from dataclasses import dataclass
from resource import RLIMIT_AS, RLIMIT_CPU, RLIMIT_FSIZE, setrlimit
from typing import Protocol, runtime_checkable

from mohh.infrastructure._bubblewrap_command import bubblewrap_command
from mohh.infrastructure._execution_inputs import validate_execution_inputs
from mohh.infrastructure._sandbox_policy import SandboxPolicy as SandboxPolicy
from mohh.infrastructure.code_validation import validate_source
from mohh.infrastructure.sandbox_runtime import OutputLimitError, run_bounded


@runtime_checkable
class SandboxExecutor(Protocol):
    def execute(self, source: str, policy: SandboxPolicy) -> object: ...


class SandboxUnavailable(RuntimeError):
    """Raised when no validated isolation backend has been configured."""


class RejectingSandbox:
    """Safe default that never evaluates generated source in-process."""

    def execute(self, source: str, policy: SandboxPolicy) -> object:
        validate_execution_inputs(source, policy)
        raise SandboxUnavailable("validated sandbox backend is not configured")


@dataclass(frozen=True)
class SandboxResult:
    """Observable result of an isolated source execution."""

    stdout: bytes
    stderr: bytes
    returncode: int


@dataclass(frozen=True)
class SandboxCapability:
    """Result of a harmless isolated probe, not a security certification."""

    available: bool
    backend: str
    diagnostic: str | None = None


_PROBE_SOURCE = "def probe():\n    return 'sandbox-ready-v1'\nprint(probe())\n"


def probe_sandbox(
    executor: SandboxExecutor, policy: SandboxPolicy
) -> SandboxCapability:
    """Check the configured executor with a fixed, non-operator payload."""
    backend = type(executor).__name__
    try:
        result = executor.execute(_PROBE_SOURCE, policy)
    except SandboxUnavailable as error:
        return SandboxCapability(False, backend, str(error))
    stdout = getattr(result, "stdout", None)
    returncode = getattr(result, "returncode", None)
    if type(stdout) is not bytes or type(returncode) is not int:
        return SandboxCapability(False, backend, "sandbox returned an invalid result")
    if returncode != 0 or stdout != b"sandbox-ready-v1\n":
        return SandboxCapability(False, backend, "sandbox probe did not complete")
    return SandboxCapability(True, backend)


class BubblewrapSandbox:
    """Execute validated source in Linux namespaces using bubblewrap."""

    def __init__(self, executable: str = "bwrap") -> None:
        self._executable = shutil.which(executable)
        if self._executable is None:
            raise SandboxUnavailable("bubblewrap is not installed")

    def execute(self, source: str, policy: SandboxPolicy) -> SandboxResult:
        validate_execution_inputs(source, policy)
        validate_source(source)
        try:
            completed, stdout, stderr = run_bounded(
                bubblewrap_command(self._executable or "bwrap", source),
                timeout=policy.max_seconds,
                max_output_bytes=policy.max_output_bytes,
                preexec=lambda: _set_limits(policy),
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise SandboxUnavailable("isolated execution failed") from error
        except OutputLimitError as error:
            raise SandboxUnavailable("sandbox output limit exceeded") from error
        if completed.returncode != 0 and stderr.startswith(b"bwrap:"):
            raise SandboxUnavailable("bubblewrap cannot initialize isolation")
        if len(stdout) + len(stderr) > policy.max_output_bytes:
            raise SandboxUnavailable("sandbox output limit exceeded")
        return SandboxResult(stdout, stderr, completed.returncode)


def _set_limits(policy: SandboxPolicy) -> None:
    cpu_seconds = max(1, int(policy.max_seconds))
    setrlimit(RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    setrlimit(RLIMIT_AS, (policy.max_memory_bytes, policy.max_memory_bytes))
    setrlimit(RLIMIT_FSIZE, (policy.max_output_bytes, policy.max_output_bytes))
