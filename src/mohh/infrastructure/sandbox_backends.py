"""Environment-selected sandbox backends for CLI execution."""

import os
from collections.abc import Callable

from mohh.infrastructure.docker_sandbox import DockerSandbox
from mohh.infrastructure.sandbox import BubblewrapSandbox, SandboxExecutor

_BACKENDS: dict[str, Callable[[], SandboxExecutor]] = {
    "bubblewrap": BubblewrapSandbox,
    "docker": DockerSandbox,
}


def sandbox_from_environment(default_backend: str = "bubblewrap") -> SandboxExecutor:
    """Build the backend requested by MOHH_SANDBOX_BACKEND, fail-closed."""
    backend = os.getenv("MOHH_SANDBOX_BACKEND", default_backend)
    factory = _BACKENDS.get(backend)
    if factory is None:
        raise ValueError(
            f"unknown sandbox backend {backend!r}; use {sorted(_BACKENDS)}"
        )
    return factory()
