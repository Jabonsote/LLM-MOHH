"""Docker isolation backend behavior on hosts that provide a daemon."""

import subprocess

import numpy as np
import pytest

from mohh.infrastructure import (
    DockerSandbox,
    SandboxPolicy,
    SandboxUnavailable,
    probe_sandbox,
    sandboxed_permutation_crossover,
)


def _daemon_available() -> bool:
    try:
        return (
            subprocess.run(
                ["docker", "info"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _daemon_available(), reason="docker daemon unavailable")
def test_docker_probe_reports_isolation_available():
    capability = probe_sandbox(DockerSandbox(), SandboxPolicy())
    assert capability.available, capability.diagnostic


@pytest.mark.skipif(not _daemon_available(), reason="docker daemon unavailable")
def test_docker_probe_fails_closed_for_missing_image():
    capability = probe_sandbox(
        DockerSandbox(image="mohh-no-such-image:latest"), SandboxPolicy()
    )
    assert not capability.available


@pytest.mark.skipif(not _daemon_available(), reason="docker daemon unavailable")
def test_docker_crossover_preserves_permutations_and_replays_seed():
    crossover = sandboxed_permutation_crossover(
        "def crossover(a, b, random_seed):\n"
        "    if random_seed % 2 == 0:\n"
        "        return a[:], b[:]\n"
        "    return b[:], a[:]\n",
        DockerSandbox(),
        SandboxPolicy(max_seconds=3.0),
    )
    first_parent = np.asarray([0, 1, 2])
    second_parent = np.asarray([2, 1, 0])

    first = crossover(first_parent, second_parent, np.random.default_rng(19))
    replay = crossover(first_parent, second_parent, np.random.default_rng(19))

    assert all(
        np.array_equal(left, right) for left, right in zip(first, replay, strict=True)
    )
    assert sorted(first[0].tolist()) == [0, 1, 2]


@pytest.mark.skipif(not _daemon_available(), reason="docker daemon unavailable")
def test_docker_batch_returns_valid_children_for_each_pair():
    crossover = sandboxed_permutation_crossover(
        "def crossover(x, y, random_seed):\n    return y, x\n",
        DockerSandbox(),
        SandboxPolicy(max_seconds=3.0),
    )
    parent_pairs = (
        (np.asarray([0, 1, 2]), np.asarray([2, 1, 0])),
        (np.asarray([1, 0, 2]), np.asarray([0, 2, 1])),
    )

    children = crossover.cross_batch(parent_pairs, np.random.default_rng(3))

    assert len(children) == 2
    assert np.array_equal(children[0][0], [2, 1, 0])
    assert np.array_equal(children[1][0], [0, 2, 1])


@pytest.mark.skipif(not _daemon_available(), reason="docker daemon unavailable")
def test_docker_reports_generated_failure_as_operator_error():
    crossover = sandboxed_permutation_crossover(
        "def crossover(x, y, random_seed):\n    raise RuntimeError('boom')\n",
        DockerSandbox(),
        SandboxPolicy(max_seconds=3.0),
    )
    with pytest.raises(RuntimeError, match="failed inside the sandbox"):
        crossover(np.asarray([0, 1]), np.asarray([1, 0]), np.random.default_rng(1))


def test_docker_sandbox_rejects_missing_executable():
    with pytest.raises(SandboxUnavailable, match="docker is not installed"):
        DockerSandbox(executable="mohh-docker-not-installed")
