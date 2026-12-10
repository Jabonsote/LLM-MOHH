"""Environment selection for approved sandbox backends."""

import pytest

from mohh.infrastructure import DockerSandbox, sandbox_from_environment
from mohh.infrastructure.sandbox import BubblewrapSandbox


def test_environment_selects_docker_backend(monkeypatch) -> None:
    monkeypatch.setenv("MOHH_SANDBOX_BACKEND", "docker")
    assert isinstance(sandbox_from_environment(), DockerSandbox)


def test_environment_defaults_to_bubblewrap(monkeypatch) -> None:
    monkeypatch.delenv("MOHH_SANDBOX_BACKEND", raising=False)
    try:
        sandbox = sandbox_from_environment()
    except RuntimeError:
        pytest.skip("bubblewrap is not installed")
    assert isinstance(sandbox, BubblewrapSandbox)


def test_environment_rejects_unknown_backend(monkeypatch) -> None:
    monkeypatch.setenv("MOHH_SANDBOX_BACKEND", "in-process")
    with pytest.raises(ValueError, match="unknown sandbox backend"):
        sandbox_from_environment()
