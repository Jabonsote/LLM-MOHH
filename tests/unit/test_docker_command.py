"""Command-level contracts for the Docker isolation backend."""

import pytest

from mohh.infrastructure._docker_command import docker_command, validate_image
from mohh.infrastructure.sandbox import SandboxPolicy


def test_docker_command_denies_network_and_writes_to_tmpfs_only() -> None:
    command = docker_command(
        "docker",
        "python:3.12-slim",
        "print(1)",
        SandboxPolicy(max_seconds=2.0, max_memory_bytes=256_000_000),
    )
    assert command[:3] == ["docker", "run", "--rm"]
    assert command[command.index("--network") + 1] == "none"
    assert command[command.index("--memory") + 1] == "256000000"
    assert command[command.index("--cpus") + 1] == "2"
    assert "--read-only" in command
    assert command[command.index("--tmpfs") + 1] == "/tmp"
    assert command[command.index("--entrypoint") + 1] == "python3"
    assert command[-4:] == ["-I", "-S", "-c", "print(1)"]


def test_docker_command_rounds_fractional_cpu_to_one() -> None:
    command = docker_command("docker", "python:3.12-slim", "pass", SandboxPolicy())
    assert command[command.index("--cpus") + 1] == "1"


def test_docker_command_caps_cpus_at_available_workers(monkeypatch) -> None:
    monkeypatch.setattr(
        "mohh.infrastructure._docker_command.available_workers", lambda: 4
    )
    command = docker_command(
        "docker",
        "python:3.12-slim",
        "pass",
        SandboxPolicy(max_seconds=30.0),
    )
    assert command[command.index("--cpus") + 1] == "4"


def test_docker_image_validation_rejects_shell_or_path_like_names() -> None:
    for image in ("", "-x", "python; rm", "python image", "/tmp/image", "..x"):
        with pytest.raises(ValueError, match="image name"):
            validate_image(image)
