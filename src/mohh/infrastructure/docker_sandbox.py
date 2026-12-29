"""Docker-backed execution for untrusted generated operators."""

import selectors
import shutil
import subprocess
from typing import TYPE_CHECKING, NoReturn

from mohh.infrastructure._docker_command import docker_command, validate_image
from mohh.infrastructure._execution_inputs import validate_execution_inputs
from mohh.infrastructure.code_validation import validate_source
from mohh.infrastructure.sandbox import (
    SandboxPolicy,
    SandboxResult,
    SandboxUnavailable,
)
from mohh.infrastructure.sandbox_runtime import OutputLimitError, run_bounded

if TYPE_CHECKING:
    pass

_UNAVAILABLE_MARKERS = (b"docker:", b"Cannot connect", b"Unable to find image")


class DockerSandbox:
    """Execute validated source in a resource-limited Docker container.

    This backend is diagnostic and local; namespace isolation via bubblewrap
    remains the preferred production boundary.
    """

    def __init__(
        self,
        executable: str = "docker",
        image: str = "python:3.12-slim",
    ) -> None:
        self._executable = shutil.which(executable)
        if self._executable is None:
            raise SandboxUnavailable("docker is not installed")
        validate_image(image)
        self._image = image

    def execute(self, source: str, policy: SandboxPolicy) -> SandboxResult:
        validate_execution_inputs(source, policy)
        validate_source(source)
        command = docker_command(
            self._executable or "docker", self._image, source, policy
        )
        try:
            completed, stdout, stderr = run_bounded(
                command,
                timeout=policy.max_seconds + 1.0,
                max_output_bytes=policy.max_output_bytes,
                preexec=lambda: None,
            )
        except subprocess.TimeoutExpired as error:
            self._fail("docker execution timed out", error)
        except OSError as error:
            self._fail("docker execution failed", error)
        except OutputLimitError as error:
            self._fail("sandbox output limit exceeded", error)
        self._guard_backend_failure(stderr)
        if len(stdout) + len(stderr) > policy.max_output_bytes:
            raise SandboxUnavailable("sandbox output limit exceeded", retryable=False)
        return SandboxResult(stdout, stderr, completed.returncode)

    def open_session(
        self,
        source: str,
        policy: SandboxPolicy,
        function_name: str = "crossover",
    ) -> "DockerSession":
        """Start one bounded container and reuse it for operator requests.

        The generated function is still executed in a fresh child process for
        every request; only the Docker/Python startup cost is amortized.
        """
        from mohh.infrastructure.sandbox import _session_source

        validate_execution_inputs(source, policy)
        validation = validate_source(source)
        return DockerSession(
            self._executable or "docker",
            self._image,
            _session_source(validation.source, function_name),
            policy,
        )

    def _guard_backend_failure(self, stderr: bytes) -> None:
        if any(stderr.startswith(marker) for marker in _UNAVAILABLE_MARKERS):
            raise SandboxUnavailable("docker cannot initialize isolation")

    @staticmethod
    def _fail(message: str, cause: Exception) -> NoReturn:
        raise SandboxUnavailable(message) from cause


class DockerSession:
    """Persistent Docker transport for isolated operator requests."""

    def __init__(
        self,
        executable: str,
        image: str,
        supervisor_source: str,
        policy: SandboxPolicy,
    ) -> None:
        self._policy = policy
        command = docker_command(executable, image, supervisor_source, policy)
        command.insert(2, "-i")
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._selector = selectors.DefaultSelector()
        if self._process.stdout is None or self._process.stdin is None:
            self.close()
            raise SandboxUnavailable("docker session pipes were not created")
        self._selector.register(self._process.stdout, selectors.EVENT_READ)

    def execute(self, payload: str) -> SandboxResult:
        if not isinstance(payload, str):
            raise TypeError("sandbox session payload must be text")
        process = self._process
        if (
            process.poll() is not None
            or process.stdin is None
            or process.stdout is None
        ):
            raise SandboxUnavailable("docker session is not running")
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
            raise SandboxUnavailable("docker session failed") from error
        if not line:
            stderr = self._read_stderr()
            self.close()
            return SandboxResult(b"", stderr, process.poll() or 1)
        value = line.rstrip(b"\n")
        if value.startswith(b"__MOHH_SANDBOX_ERROR__"):
            return SandboxResult(b"", value, 1)
        return SandboxResult(value, b"", 0)

    def close(self) -> None:
        selector = getattr(self, "_selector", None)
        if selector is not None:
            try:
                selector.close()
            except OSError:
                pass
        process = getattr(self, "_process", None)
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
        try:
            return (
                self._process.stderr.read(self._policy.max_output_bytes)
                if self._process.stderr
                else b""
            )
        except OSError:
            return b""
