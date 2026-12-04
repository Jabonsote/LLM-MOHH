"""Explicit boundaries for executing untrusted generated operators."""

import shutil
import subprocess
from dataclasses import dataclass
from math import isfinite
from resource import RLIMIT_AS, RLIMIT_CPU, setrlimit
from typing import Protocol

from mohh.infrastructure.code_validation import validate_source


@dataclass(frozen=True)
class SandboxPolicy:
    network: bool = False
    max_seconds: float = 1.0
    max_output_bytes: int = 1_000_000
    max_memory_bytes: int = 256_000_000

    def __post_init__(self) -> None:
        if (
            type(self.network) is not bool
            or isinstance(self.max_seconds, bool)
            or not isinstance(self.max_seconds, (int, float))
            or not isfinite(float(self.max_seconds))
            or isinstance(self.max_output_bytes, bool)
            or not isinstance(self.max_output_bytes, int)
            or isinstance(self.max_memory_bytes, bool)
            or not isinstance(self.max_memory_bytes, int)
            or self.network
            or self.max_seconds <= 0
            or self.max_output_bytes < 1
            or self.max_memory_bytes < 1
        ):
            raise ValueError("sandbox policy must deny network and use positive limits")


class SandboxExecutor(Protocol):
    def execute(self, source: str, policy: SandboxPolicy) -> object: ...


class SandboxUnavailable(RuntimeError):
    """Raised when no validated isolation backend has been configured."""


class RejectingSandbox:
    """Safe default that never evaluates generated source in-process."""

    def execute(self, source: str, policy: SandboxPolicy) -> object:
        _validate_execution_inputs(source, policy)
        raise SandboxUnavailable("validated sandbox backend is not configured")


@dataclass(frozen=True)
class SandboxResult:
    """Observable result of an isolated source execution."""

    stdout: bytes
    stderr: bytes
    returncode: int


class BubblewrapSandbox:
    """Execute validated source in Linux namespaces using bubblewrap."""

    def __init__(self, executable: str = "bwrap") -> None:
        self._executable = shutil.which(executable)
        if self._executable is None:
            raise SandboxUnavailable("bubblewrap is not installed")

    def execute(self, source: str, policy: SandboxPolicy) -> SandboxResult:
        _validate_execution_inputs(source, policy)
        validate_source(source)
        try:
            completed = subprocess.run(
                self._command(source),
                capture_output=True,
                check=False,
                env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"},
                timeout=policy.max_seconds,
                preexec_fn=lambda: _set_limits(policy),
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise SandboxUnavailable("isolated execution failed") from error
        if completed.returncode != 0 and completed.stderr.startswith(b"bwrap:"):
            raise SandboxUnavailable("bubblewrap cannot initialize isolation")
        if len(completed.stdout) + len(completed.stderr) > policy.max_output_bytes:
            raise SandboxUnavailable("sandbox output limit exceeded")
        return SandboxResult(completed.stdout, completed.stderr, completed.returncode)

    def _command(self, source: str) -> list[str]:
        return [
            self._executable or "bwrap",
            "--die-with-parent",
            "--unshare-all",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/bin",
            "/bin",
            "--ro-bind",
            "/lib",
            "/lib",
            "--ro-bind",
            "/lib64",
            "/lib64",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--chdir",
            "/tmp",
            "/usr/bin/python3",
            "-I",
            "-S",
            "-c",
            source,
        ]


def _set_limits(policy: SandboxPolicy) -> None:
    cpu_seconds = max(1, int(policy.max_seconds))
    setrlimit(RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    setrlimit(RLIMIT_AS, (policy.max_memory_bytes, policy.max_memory_bytes))


def _validate_execution_inputs(source: str, policy: SandboxPolicy) -> None:
    if not isinstance(source, str):
        raise TypeError("sandbox source must be text")
    if not isinstance(policy, SandboxPolicy):
        raise TypeError("sandbox policy must be a SandboxPolicy")
