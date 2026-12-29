"""Explicit boundaries for executing untrusted generated operators."""

import selectors
import shutil
import subprocess
import textwrap
import threading
from dataclasses import dataclass
from resource import RLIMIT_AS, RLIMIT_CPU, RLIMIT_FSIZE, setrlimit
from typing import Protocol, runtime_checkable

from mohh.infrastructure._bubblewrap_command import (
    bubblewrap_command,
    bubblewrap_session_command,
)
from mohh.infrastructure._execution_inputs import validate_execution_inputs
from mohh.infrastructure._sandbox_policy import SandboxPolicy as SandboxPolicy
from mohh.infrastructure.code_validation import validate_source
from mohh.infrastructure.sandbox_runtime import OutputLimitError, run_bounded


@runtime_checkable
class SandboxExecutor(Protocol):
    def execute(self, source: str, policy: SandboxPolicy) -> "SandboxResult": ...


class SandboxSession(Protocol):
    def execute(self, payload: str) -> "SandboxResult": ...

    def close(self) -> None: ...


class SandboxUnavailable(RuntimeError):
    """Raised when no validated isolation backend has been configured."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        self.retryable = retryable
        super().__init__(message)


class RejectingSandbox:
    """Safe default that never evaluates generated source in-process."""

    def execute(self, source: str, policy: SandboxPolicy) -> "SandboxResult":
        validate_execution_inputs(source, policy)
        raise SandboxUnavailable("validated sandbox backend is not configured")


@dataclass(frozen=True)
class SandboxResult:
    """Observable result of an isolated source execution."""

    stdout: bytes
    stderr: bytes
    returncode: int

    def __post_init__(self) -> None:
        if type(self.stdout) is not bytes or type(self.stderr) is not bytes:
            raise SandboxUnavailable(
                "sandbox returned a malformed result", retryable=False
            )
        if type(self.returncode) is not int:
            raise SandboxUnavailable(
                "sandbox returned a malformed result", retryable=False
            )


def require_sandbox_result(value: object) -> SandboxResult:
    """Validate an executor/session result at the trust boundary."""
    if not isinstance(value, SandboxResult):
        raise SandboxUnavailable("sandbox returned a malformed result", retryable=False)
    return value


def normalize_session_result(
    stdout: bytes, stderr: bytes, returncode: int
) -> SandboxResult:
    """Map the shared session error marker into stderr, once for every backend."""
    value = stdout.rstrip(b"\n")
    if value.startswith(b"__MOHH_SANDBOX_ERROR__"):
        return SandboxResult(b"", value, 1)
    return SandboxResult(value, stderr, returncode)


@dataclass(frozen=True)
class SandboxCapability:
    """Result of a harmless isolated probe, not a security certification."""

    available: bool
    backend: str
    diagnostic: str | None = None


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
            raise SandboxUnavailable(
                "sandbox output limit exceeded", retryable=False
            ) from error
        if completed.returncode != 0 and stderr.startswith(b"bwrap:"):
            raise SandboxUnavailable("bubblewrap cannot initialize isolation")
        if len(stdout) + len(stderr) > policy.max_output_bytes:
            raise SandboxUnavailable("sandbox output limit exceeded", retryable=False)
        return SandboxResult(stdout, stderr, completed.returncode)

    def open_session(
        self,
        source: str,
        policy: SandboxPolicy,
        function_name: str = "crossover",
    ) -> "BubblewrapSession":
        """Start one isolated supervisor that forks a fresh request worker."""
        validate_execution_inputs(source, policy)
        validation = validate_source(source)
        return BubblewrapSession(
            self._executable or "bwrap", validation.source, policy, function_name
        )


class BubblewrapSession:
    """Persistent namespace with process isolation for every operator request.

    Bubblewrap and the Python interpreter start once. Each request is handled by
    a fresh child process, where the resource limits are reapplied and the
    generated source is executed in a new namespace. A timeout terminates the
    whole session, preventing a stuck request from surviving its budget.
    """

    def __init__(
        self,
        executable: str,
        source: str,
        policy: SandboxPolicy,
        function_name: str,
    ) -> None:
        self._policy = policy
        # A session is a request/response stream.  Concurrent writers can
        # otherwise interleave payloads and silently attribute one operator's
        # response to another request.
        self._lock = threading.RLock()
        self._process = subprocess.Popen(
            bubblewrap_session_command(
                executable, _session_source(source, function_name)
            ),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"},
        )
        self._selector = selectors.DefaultSelector()
        if self._process.stdout is None or self._process.stdin is None:
            self.close()
            raise SandboxUnavailable("isolated session pipes were not created")
        self._selector.register(self._process.stdout, selectors.EVENT_READ)

    def execute(self, payload: str) -> SandboxResult:
        if not isinstance(payload, str):
            raise TypeError("sandbox session payload must be text")
        with self._lock:
            process = self._process
            if (
                process.poll() is not None
                or process.stdin is None
                or process.stdout is None
            ):
                raise SandboxUnavailable("isolated session is not running")
            try:
                process.stdin.write((payload + "\n").encode("utf-8"))
                process.stdin.flush()
                events = self._selector.select(self._policy.max_seconds)
                if not events:
                    self.close()
                    raise SandboxUnavailable("isolated execution timed out")
                line = process.stdout.readline(self._policy.max_output_bytes + 1)
                if len(line) > self._policy.max_output_bytes:
                    self.close()
                    raise SandboxUnavailable(
                        "sandbox output limit exceeded", retryable=False
                    )
            except (BrokenPipeError, OSError) as error:
                self.close()
                raise SandboxUnavailable("isolated execution failed") from error
            if not line:
                stderr = self._read_stderr()
                if stderr.startswith(b"bwrap:"):
                    self.close()
                    raise SandboxUnavailable("bubblewrap cannot initialize isolation")
                return normalize_session_result(b"", stderr, process.poll() or 1)
            return normalize_session_result(line, b"", 0)

    def close(self) -> None:
        with getattr(self, "_lock", threading.RLock()):
            process = getattr(self, "_process", None)
            selector = getattr(self, "_selector", None)
            if selector is not None:
                try:
                    selector.close()
                except OSError:
                    pass
            if process is None:
                return
            try:
                if process.poll() is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    process.wait()
            finally:
                for stream in (process.stdin, process.stdout, process.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass

    def _read_stderr(self) -> bytes:
        process = self._process
        try:
            return (
                process.stderr.read(self._policy.max_output_bytes)
                if process.stderr
                else b""
            )
        except OSError:
            return b""

    def __enter__(self) -> "BubblewrapSession":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _session_source(source: str, function_name: str) -> str:
    """Create the trusted supervisor program embedded in the namespace."""
    return textwrap.dedent(
        f"""
        import contextlib, io, json, os, resource, sys

        _SOURCE = {source!r}
        _FUNCTION = {function_name!r}
        _ERROR = "__MOHH_SANDBOX_ERROR__"

        def _run(request):
            read_fd, write_fd = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(read_fd)
                try:
                    os.dup2(write_fd, 1)
                    os.dup2(write_fd, 2)
                    os.close(write_fd)
                    limit = int(request["max_cpu_seconds"])
                    memory = int(request["max_memory_bytes"])
                    output = int(request["max_output_bytes"])
                    resource.setrlimit(resource.RLIMIT_CPU, (limit, limit))
                    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
                    resource.setrlimit(resource.RLIMIT_FSIZE, (output, output))
                    namespace = {{}}
                    exec(_SOURCE, namespace, namespace)
                    values = request["inputs"]
                    captured = io.StringIO()
                    with (
                        contextlib.redirect_stdout(captured),
                        contextlib.redirect_stderr(captured),
                    ):
                        result = [
                            namespace[_FUNCTION](a, b, seed)
                            for a, b, seed in values
                        ]
                    if len(captured.getvalue().encode("utf-8")) > output:
                        raise RuntimeError("sandbox output limit exceeded")
                    encoded = json.dumps(result, separators=(",", ":"))
                    os.write(1, encoded.encode("utf-8"))
                    os._exit(0)
                except BaseException as error:
                    message = (type(error).__name__ + ": " + str(error))[:4096]
                    try:
                        os.write(1, (_ERROR + message).encode("utf-8"))
                    finally:
                        os._exit(1)
            os.close(write_fd)
            chunks = []
            total = 0
            while True:
                chunk = os.read(read_fd, 65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > int(request["max_output_bytes"]):
                    os.kill(pid, 9)
                    os.waitpid(pid, 0)
                    os.close(read_fd)
                    return _ERROR + "sandbox output limit exceeded", 1
                chunks.append(chunk)
            _, status = os.waitpid(pid, 0)
            os.close(read_fd)
            value = b"".join(chunks).decode("utf-8", errors="replace")
            return value, os.waitstatus_to_exitcode(status)

        for line in sys.stdin:
            try:
                request = json.loads(line)
                value, code = _run(request)
                if code == 0:
                    print("__MOHH_OPERATOR_RESULT__" + value, flush=True)
                else:
                    print(value, flush=True)
            except BaseException as error:
                print(_ERROR + type(error).__name__ + ": " + str(error), flush=True)
        """
    ).strip()


def _set_limits(policy: SandboxPolicy) -> None:
    cpu_seconds = max(1, int(policy.max_seconds))
    setrlimit(RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    setrlimit(RLIMIT_AS, (policy.max_memory_bytes, policy.max_memory_bytes))
    setrlimit(RLIMIT_FSIZE, (policy.max_output_bytes, policy.max_output_bytes))
