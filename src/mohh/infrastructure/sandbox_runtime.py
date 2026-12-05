"""Bounded subprocess output capture for isolated execution backends."""

import subprocess
import tempfile
from collections.abc import Callable
from typing import BinaryIO


class OutputLimitError(RuntimeError):
    """Raised when isolated process output exceeds its configured bound."""


def run_bounded(
    command: list[str],
    *,
    timeout: float,
    max_output_bytes: int,
    preexec: Callable[[], None],
) -> tuple[subprocess.CompletedProcess[bytes], bytes, bytes]:
    """Capture output to file-backed streams with child file-size limits."""
    with (
        tempfile.TemporaryFile() as stdout_file,
        tempfile.TemporaryFile() as stderr_file,
    ):
        completed = subprocess.run(
            command,
            stdout=stdout_file,
            stderr=stderr_file,
            check=False,
            env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"},
            timeout=timeout,
            preexec_fn=preexec,
        )
        stdout = _read_output(stdout_file, max_output_bytes)
        stderr = _read_output(stderr_file, max_output_bytes)
        return completed, stdout, stderr


def _read_output(stream: BinaryIO, maximum: int) -> bytes:
    stream.seek(0, 2)
    if stream.tell() > maximum:
        raise OutputLimitError("sandbox output limit exceeded")
    stream.seek(0)
    return stream.read(maximum + 1)
